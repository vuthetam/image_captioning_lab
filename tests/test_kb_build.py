"""Incremental KB construction with real Parquet/FAISS and offline model fixtures."""

from contextlib import ExitStack
import json
import logging
import multiprocessing
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import faiss
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from script.shared import build_kb_i2t_index as index_script
from script.shared import build_kb_i2t_metadata as metadata_script
from src.shared.config import (
    I2T_KB_FAISS_INDEX_PATH,
    I2T_KB_METADATA_PATH,
)


INDEX_NAME = I2T_KB_FAISS_INDEX_PATH.name
METADATA_NAME = I2T_KB_METADATA_PATH.name


def facts(caption):
    return dict(objects=[caption], attributes=[], triplets=[], object_texts=[caption],
                attribute_texts=[], triplet_texts=[])


def row(imgid, caption):
    return dict(imgid=imgid, filepath='', filename='', caption=caption, tokens=[caption], **facts(caption))


def vectors(captions):
    values = torch.tensor([int(caption) + 1 for caption in captions], dtype=torch.float32)
    return torch.nn.functional.normalize(torch.stack([torch.ones_like(values), values], dim=1), dim=-1)


def write_shared_error_log(path, rank):
    handler = metadata_script._SharedErrorLogHandler(path)
    try:
        for position in range(20):
            message = json.dumps({'rank': rank, 'position': position,
                                  'caption': 'caption lỗi ' * 200}, ensure_ascii=False)
            handler.handle(logging.LogRecord('test', logging.WARNING, __file__, 0, message, (), None))
    finally:
        handler.close()


class CaptionEncoder:
    visual = SimpleNamespace(output_dim=2)

    def __init__(self):
        self.captions = []

    def encode_text(self, tokens):
        captions = [str(value) for value in tokens[:, 0].tolist()]
        self.captions.extend(captions)
        return vectors(captions)


class KBBuildTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source, self.output = self.root / 'old', self.root / 'new'
        self.source.mkdir()
        self.old_rows = [row(1, '0'), row(2, '1')]
        pq.write_table(pa.Table.from_pylist(self.old_rows, schema=metadata_script.metadata_schema()),
                       self.source / METADATA_NAME)
        index = faiss.IndexFlatIP(2)
        index.add(vectors(['0', '1']).numpy())
        faiss.write_index(index, str(self.source / INDEX_NAME))
        self.input = self.root / 'input.parquet'
        pd.DataFrame([dict(imgid=i, caption=c, tokens=[c]) for i, c in
                      [(1, '0'), (1, '2'), (3, '0'), (3, '0')]]).to_parquet(self.input, index=False)
        self.state = SimpleNamespace(device='cpu', process_index=0, num_processes=1,
                                     is_main_process=True, wait_for_everyone=lambda: None)

    def metadata(self, mode='append', source=None, output=None, rejected_captions=()):
        source = self.source if source is None else source
        output = self.output if output is None else output
        args = ['--mode', mode, '--input-path', str(self.input), '--output-dir', str(output)]
        if mode == 'append':
            args.extend(['--source-dir', str(source)])
        parser = SimpleNamespace(parse=Mock(side_effect=lambda captions, **kw: [
            None if caption in rejected_captions else caption for caption in captions
        ]))
        with patch.object(metadata_script, 'PartialState', return_value=self.state), \
                patch.object(metadata_script, 'CheckedParser', return_value=parser) as loader, \
                patch.object(metadata_script, 'GraphLinearizer', return_value=SimpleNamespace(normalize=facts)), \
                patch.object(metadata_script, 'model_info', return_value=SimpleNamespace(sha='test')):
            metadata_script.main(args)
        return parser, loader

    def index(self, mode='append', source=None, output=None):
        source = self.source if source is None else source
        output = self.output if output is None else output
        args = ['--mode', mode, '--metadata-dir', str(output)]
        if mode == 'append':
            args.extend(['--source-dir', str(source)])
        encoder = CaptionEncoder()
        tokenizer = lambda captions: torch.tensor([[int(caption)] for caption in captions])
        with patch.object(index_script, 'PartialState', return_value=self.state), \
                patch.object(index_script, 'load_openclip_retrieval_components',
                             return_value=(encoder, None, tokenizer)) as loader:
            index_script.main(args)
        return encoder, loader

    def assert_pair(self, directory, expected_rows):
        stored = pq.read_table(directory / METADATA_NAME).to_pylist()
        self.assertEqual(stored, expected_rows)
        index = faiss.read_index(str(directory / INDEX_NAME))
        self.assertEqual(index.ntotal, len(expected_rows))
        np.testing.assert_allclose(index.reconstruct_n(0, index.ntotal),
                                   vectors([record['caption'] for record in expected_rows]).numpy(), atol=1e-7)

    def test_append_only_processes_new_records_and_preserves_source(self):
        before = {path.name: path.read_bytes() for path in self.source.iterdir()}
        parser, _ = self.metadata()
        self.assertEqual(parser.parse.call_args.args[0], ['2', '0'])
        encoder, _ = self.index()
        self.assertEqual(encoder.captions, ['2', '0'])
        self.assert_pair(self.output, self.old_rows + [row(1, '2'), row(3, '0')])
        self.assertEqual({path.name: path.read_bytes() for path in self.source.iterdir()}, before)
        self.assertEqual({path.name for path in self.output.iterdir()},
                         {METADATA_NAME, INDEX_NAME, 'kb_i2t_manifest.json',
                          Path(METADATA_NAME).with_suffix('.errors.log').name})

    def test_metadata_append_only_needs_source_metadata(self):
        (self.source / INDEX_NAME).unlink()
        self.metadata()
        self.assertEqual(pq.read_table(self.output / METADATA_NAME).to_pylist(),
                         self.old_rows + [row(1, '2'), row(3, '0')])
        self.assertIsNone(pq.read_schema(self.output / METADATA_NAME).metadata)

    def test_skipped_graphs_keep_metadata_and_index_aligned(self):
        for mode, rejected, expected in [
            ('append', ('2',), self.old_rows + [row(3, '0')]),
            ('overwrite', ('2',), [row(1, '0'), row(3, '0')]),
            ('append', ('0', '2'), self.old_rows),
        ]:
            with self.subTest(mode=mode, rejected=rejected), \
                    self.assertLogs('script.shared.build_kb_i2t_metadata', level='WARNING'):
                self.metadata(mode=mode, rejected_captions=rejected)
            self.index(mode=mode)
            self.assert_pair(self.output, expected)

    def test_multiple_processes_write_one_complete_error_log(self):
        log_path = self.root / 'shared.errors.log'
        context = multiprocessing.get_context('spawn')
        processes = [context.Process(target=write_shared_error_log, args=(str(log_path), rank))
                     for rank in range(2)]
        try:
            for process in processes:
                process.start()
            for process in processes:
                process.join(timeout=45)
                self.assertEqual(process.exitcode, 0)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)
        records = [json.loads(line) for line in log_path.read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(records), 40)
        self.assertEqual({(record['rank'], record['position']) for record in records},
                         {(rank, position) for rank in range(2) for position in range(20)})
        self.assertTrue(all(record['caption'] == 'caption lỗi ' * 200 for record in records))

    def test_in_place_append_and_repeated_runs_do_not_duplicate_or_load_models(self):
        self.metadata(output=self.source)
        self.index(output=self.source)
        expected = self.old_rows + [row(1, '2'), row(3, '0')]
        self.assert_pair(self.source, expected)
        # Repeating just index append, then repeating the whole pair, are both safe.
        _, index_loader = self.index(output=self.source)
        index_loader.assert_not_called()
        _, parser_loader = self.metadata(source=self.source, output=self.source)
        parser_loader.assert_not_called()
        _, index_loader = self.index(output=self.source)
        index_loader.assert_not_called()
        self.assert_pair(self.source, expected)

    def test_overwrite_creates_or_replaces_without_retaining_old_records(self):
        for _ in range(2):
            parser, _ = self.metadata(mode='overwrite')
            self.assertEqual(parser.parse.call_args.args[0], ['0', '2', '0'])
            encoder, _ = self.index(mode='overwrite')
            self.assertEqual(encoder.captions, ['0', '2', '0'])
            self.assert_pair(self.output, [row(1, '0'), row(1, '2'), row(3, '0')])

    def test_input_deduplication_uses_image_and_caption_without_sentid(self):
        original = dict(imgid=1, filepath='train', filename='a.jpg', raw='caption',
                        tokens=['caption'], sentid=1)
        frame = pd.DataFrame([
            original,
            dict(original, sentid=2),
            dict(original, filename='b.jpg'),
            dict(original, filepath='other'),
            dict(original, imgid=2),
            dict(original, raw='another caption'),
        ])
        filtered = metadata_script.filter_new_captions(frame, 'raw')
        pd.testing.assert_frame_equal(filtered, frame.iloc[[0, 2, 3, 4, 5]].reset_index(drop=True))

    def test_overwrite_can_reencode_existing_metadata_with_another_encoder(self):
        self.metadata()
        self.index()
        with patch.object(index_script, 'RETRIEVAL_OPENCLIP_MODEL_ID', 'another-encoder'):
            encoder, _ = self.index(mode='overwrite')
            _, loader = self.index(source=self.output, output=self.output)
            loader.assert_not_called()
        self.assertEqual(encoder.captions, ['0', '1', '2', '0'])
        self.metadata(source=self.output, output=self.source)

    def test_no_new_records_can_be_copied_to_a_different_directory(self):
        pd.DataFrame([dict(imgid=1, caption='0', tokens=['0'])]).to_parquet(self.input)
        _, parser_loader = self.metadata()
        _, index_loader = self.index()
        parser_loader.assert_not_called()
        index_loader.assert_not_called()
        self.assert_pair(self.output, self.old_rows)

    def test_invalid_source_size_and_dimensions_preserve_existing_output(self):
        self.metadata()
        target = self.output / INDEX_NAME
        target.write_bytes(b'previous output')
        other = faiss.IndexFlatIP(2)
        other.add(vectors(['0', '1', '2', '3', '4']).numpy())
        faiss.write_index(other, str(self.source / INDEX_NAME))
        with self.assertRaisesRegex(ValueError, 'more vectors'):
            self.index()
        self.assertEqual(target.read_bytes(), b'previous output')
        other = faiss.IndexFlatIP(3)
        other.add(np.ones((2, 3), dtype=np.float32))
        faiss.write_index(other, str(self.source / INDEX_NAME))
        with self.assertRaisesRegex(ValueError, 'dimension differs'):
            self.index()
        self.assertEqual(target.read_bytes(), b'previous output')

    def test_failed_graph_or_embedding_generation_preserves_existing_output(self):
        self.output.mkdir()
        target = self.output / METADATA_NAME
        target.write_bytes(b'previous metadata')
        with patch.object(metadata_script, 'build_metadata', side_effect=RuntimeError('parse failed')):
            with self.assertRaisesRegex(RuntimeError, 'parse failed'):
                self.metadata()
        self.assertEqual(target.read_bytes(), b'previous metadata')
        self.metadata()
        index_target = self.output / INDEX_NAME
        index_target.write_bytes(b'previous index')
        with patch.object(index_script, 'build_caption_index', side_effect=RuntimeError('encode failed')):
            with self.assertRaisesRegex(RuntimeError, 'encode failed'):
                self.index()
        self.assertEqual(index_target.read_bytes(), b'previous index')

    def test_index_can_finish_missing_vectors_after_metadata_is_rerun(self):
        self.metadata(output=self.source)
        _, loader = self.metadata(output=self.source)
        loader.assert_not_called()
        encoder, _ = self.index(output=self.source)
        self.assertEqual(encoder.captions, ['2', '0'])
        self.assert_pair(self.source, self.old_rows + [row(1, '2'), row(3, '0')])

    def test_append_shards_keep_the_old_prefix_and_encode_each_new_row_once(self):
        pieces = self.root / 'pieces'
        pieces.mkdir()
        target = pieces / METADATA_NAME
        with patch.object(metadata_script, 'CheckedParser', return_value=SimpleNamespace(
                parse=lambda captions, **kw: captions)), patch.object(metadata_script, 'GraphLinearizer',
                return_value=SimpleNamespace(normalize=facts)):
            for rank in range(3):
                metadata_script.build_metadata(self.input, target, 'test', 'cpu', rank, 3,
                                               source_metadata_path=self.source / METADATA_NAME)
        merged = pieces / 'merged.parquet'
        metadata_script.merge_shards(3, target, merged, self.source / METADATA_NAME)
        rows = pq.read_table(merged).to_pylist()
        self.assertEqual(rows[:2], self.old_rows)
        self.assertCountEqual(rows[2:], [row(1, '2'), row(3, '0')])
        encoder = CaptionEncoder()
        with patch.object(index_script, 'load_openclip_retrieval_components', return_value=(
                encoder, None, lambda texts: torch.tensor([[int(text)] for text in texts]))):
            for rank in range(3):
                index_script.build_caption_index(merged, pieces / INDEX_NAME, 'cpu', rank, 3, start_row=2)
        pending = index_script.merge_index_shards(pieces / INDEX_NAME, 3, expected_rows=2)
        self.assertCountEqual(encoder.captions, ['2', '0'])
        added = faiss.read_index(str(pending))
        np.testing.assert_allclose(added.reconstruct_n(0, 2), vectors([r['caption'] for r in rows[2:]]), atol=1e-7)

    def test_full_scripts_preserve_row_vector_alignment_across_process_counts(self):
        # Simulate non-main ranks first and rank zero last so every shard exists
        # when main() publishes results. This checks the actual script branches,
        # not distributed barriers or GPU execution.
        cases = [('append', inplace, metadata_processes, index_processes, new_count)
                 for inplace in (False, True)
                 for metadata_processes, index_processes, new_count in
                 [(1, 1, 0), (1, 3, 7), (3, 1, 7), (2, 3, 9), (4, 2, 1), (4, 5, 2)]]
        cases.extend([('overwrite', False, 2, 3, 9), ('overwrite', True, 4, 5, 1)])
        for case_number, (mode, inplace, metadata_processes, index_processes, new_count) in enumerate(cases):
            with self.subTest(mode=mode, inplace=inplace, metadata_processes=metadata_processes,
                              index_processes=index_processes, new_count=new_count):
                root = self.root / f'case_{case_number}'
                self.source = root / 'source'
                self.source.mkdir(parents=True)
                self.output = self.source if inplace else root / 'output'
                self.output.mkdir(exist_ok=True)
                self.input = root / 'captions.parquet'
                self.old_rows = [row(number + 1, str(number)) for number in range(3)]
                pq.write_table(pa.Table.from_pylist(self.old_rows, schema=metadata_script.metadata_schema()),
                               self.source / METADATA_NAME, row_group_size=2)
                old_index = faiss.IndexFlatIP(2)
                old_index.add(vectors(['0', '1', '2']).numpy())
                faiss.write_index(old_index, str(self.source / INDEX_NAME))
                source_files = {path.name: path.read_bytes() for path in self.source.iterdir()}
                new_rows = [row(10 + number, str(3 + number)) for number in range(new_count)]
                input_rows = [self.old_rows[0], *new_rows, *new_rows[:1]]
                # Exercise both accepted caption column names.
                frame = pd.DataFrame(input_rows)
                if case_number % 2:
                    frame = frame.rename(columns={'caption': 'raw'})
                frame.to_parquet(self.input, index=False)
                # Non-main ranks read the FACTUAL revision written by rank zero.
                # Prepopulate that small file for this sequential rank simulation.
                manifest = self.output / metadata_script.I2T_KB_MANIFEST_PATH.name
                manifest.write_text(json.dumps({'model': metadata_script.SCENE_GRAPH_MODEL,
                                                'revision': 'test'}), encoding='utf-8')

                for rank in [*range(1, metadata_processes), 0]:
                    self.state = SimpleNamespace(device='cpu', process_index=rank,
                                                 num_processes=metadata_processes, is_main_process=rank == 0,
                                                 wait_for_everyone=lambda: None)
                    self.metadata(mode=mode)
                selected = new_rows if mode == 'append' else [self.old_rows[0], *new_rows]
                suffix = [record for rank in range(metadata_processes)
                          for record in selected[rank::metadata_processes]]
                expected_rows = self.old_rows + suffix if mode == 'append' else suffix
                self.assertEqual(pq.read_table(self.output / METADATA_NAME).to_pylist(), expected_rows)

                with patch.object(index_script, 'KB_I2T_INDEX_BATCH_SIZE', 2):
                    for rank in [*range(1, index_processes), 0]:
                        self.state = SimpleNamespace(device='cpu', process_index=rank,
                                                     num_processes=index_processes, is_main_process=rank == 0,
                                                     wait_for_everyone=lambda: None)
                        self.index(mode=mode)
                # Compare every reconstructed FAISS vector to its exact caption
                # row, so equal counts alone cannot make this assertion pass.
                self.assert_pair(self.output, expected_rows)
                if not inplace:
                    self.assertEqual({path.name: path.read_bytes() for path in self.source.iterdir()}, source_files)


class KBOptionsTests(unittest.TestCase):
    def test_metadata_output_directory_is_the_index_metadata_directory(self):
        metadata_args = metadata_script.parse_build_args(
            ['--output-dir', 'new_kb', '--input-path', 'captions.parquet'])
        index_args = index_script.parse_build_args(['--metadata-dir', 'new_kb'])
        self.assertEqual(metadata_args.output_dir, index_args.metadata_dir)
        self.assertEqual(metadata_args.input_path, Path('captions.parquet'))
        for args in (['--output-dir', 'new_kb'], ['--input-path', 'captions.parquet']):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                index_script.parse_build_args(args)

    def test_modes_require_source_only_for_append(self):
        for script in (metadata_script, index_script):
            self.assertEqual(script.parse_build_args([]).mode, 'overwrite')
            self.assertEqual(script.parse_build_args(['--mode', 'append', '--source-dir', 'old']).source_dir,
                             Path('old'))
            for args in (['--mode', 'append'], ['--source-dir', 'old'], ['--mode', 'create']):
                with self.subTest(args=args, script=script.__name__), self.assertRaises(SystemExit):
                    script.parse_build_args(args)

    def test_kb_name_selects_matching_named_knowledge_base_and_contexts(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as patches:
            overrides = {name: directory for name in ['ARTIFACTS_DIR', 'CHECKPOINTS_DIR', 'RESULT_DIR',
                                                      'VISUAL_FEATURES_DIR', 'IMAGE_EMBEDDINGS_DIR']}
            patches.enter_context(patch.dict('os.environ', overrides))
            patches.enter_context(patch('dotenv.load_dotenv'))
            path = Path(__file__).resolve().parents[1] / 'src/shared/config.py'
            import os
            # A stale environment override must no longer split contexts from the KB.
            os.environ['RAG_CONTEXTS_SUBDIR'] = 'custom_contexts'
            os.environ.pop('I2T_KB_METADATA_PATH', None)
            os.environ.pop('KB_NAME', None)
            defaults = runpy.run_path(str(path))
            root = Path(directory) / defaults['RETRIEVAL_SAFE_NAME']
            for split in ['TRAIN', 'VAL_CAPTION', 'VAL', 'TEST']:
                self.assertEqual(defaults[f'{split}_DF_PATH'],
                                 Path(directory) / 'split/mscoco' / f'{split.lower()}_df.parquet')
            self.assertEqual(defaults['KB_DIR'], root / 'knowledge_base/kb')
            self.assertEqual(defaults['RAG_CONTEXTS_DIR'], root / 'rag_contexts/kb')
            for name in ['kb', 'kb_v2']:
                os.environ['KB_NAME'] = name
                config = runpy.run_path(str(path))
                root = Path(directory) / config['RETRIEVAL_SAFE_NAME']
                kb_dir = root / 'knowledge_base' / name
                contexts_dir = root / 'rag_contexts' / name
                self.assertEqual(config['KB_DIR'], kb_dir)
                self.assertEqual(config['I2T_KB_METADATA_PATH'], kb_dir / METADATA_NAME)
                self.assertEqual(config['I2T_KB_FAISS_INDEX_PATH'], kb_dir / INDEX_NAME)
                self.assertEqual(config['I2T_KB_MANIFEST_PATH'], kb_dir / 'kb_i2t_manifest.json')
                self.assertEqual(config['RAG_CONTEXTS_DIR'], contexts_dir)
                self.assertNotIn('RAG_CONTEXTS_SUBDIR', config)
                for split in ['TRAIN', 'VAL', 'TEST']:
                    self.assertEqual(config[f'{split}_I2T_PATH'], contexts_dir / f'{split.lower()}_i2t_contexts.parquet')
            for name in ['', '../outside', str(Path(directory).resolve())]:
                os.environ['KB_NAME'] = name
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'KB_NAME'):
                    runpy.run_path(str(path))


if __name__ == '__main__':
    unittest.main()
