"""Tiny real-Parquet/FAISS fixtures; no encoders, GPUs or data loaders."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import faiss
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from script.shared import merge_kb_i2t as script


class MergeKBTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.first, self.second, self.output = [self.root / name for name in ('a', 'b', 'merged')]
        self.schema = pa.schema([('imgid', pa.int64()), ('caption', pa.string()),
                                 ('tokens', pa.list_(pa.string()))])
        self.manifest = {'model': 'test-factual', 'revision': 'fixed'}
        self.first_rows = [dict(imgid=1, caption='first', tokens=['first']),
                           dict(imgid=1, caption='second', tokens=['second'])]
        self.second_rows = [dict(imgid=1000000, caption='third', tokens=['third'])]
        self.first_vectors = np.array([[1., 0.], [0., 1.]], dtype=np.float32)
        self.second_vectors = np.array([[-1., 0.]], dtype=np.float32)
        self.write_kb(self.first, self.first_rows, self.first_vectors)
        self.write_kb(self.second, self.second_rows, self.second_vectors)

    def write_kb(self, directory, rows, vectors):
        directory.mkdir(exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows, schema=self.schema),
                       directory / script.I2T_KB_METADATA_PATH.name)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(directory / script.I2T_KB_FAISS_INDEX_PATH.name))
        (directory / script.I2T_KB_MANIFEST_PATH.name).write_text(json.dumps(self.manifest), encoding='utf-8')

    def source_bytes(self):
        return {path: path.read_bytes() for directory in (self.first, self.second)
                for path in directory.iterdir()}

    def merge(self):
        with redirect_stdout(io.StringIO()):
            return script.merge_kbs([self.first, self.second], self.output)

    def test_cli_preserves_source_order_and_every_metadata_vector_pair(self):
        third = self.root / 'c'
        third_rows = [dict(imgid=2000000, caption='fourth', tokens=['fourth'])]
        third_vectors = np.array([[0., -1.]], dtype=np.float32)
        self.write_kb(third, third_rows, third_vectors)
        previous = self.source_bytes()
        with redirect_stdout(io.StringIO()):
            script.main(['--source-dirs', str(self.second), str(self.first), str(third),
                         '--output-dir', str(self.output)])
        rows = pq.read_table(self.output / script.I2T_KB_METADATA_PATH.name).to_pylist()
        self.assertEqual(rows, self.second_rows + self.first_rows + third_rows)
        index = faiss.read_index(str(self.output / script.I2T_KB_FAISS_INDEX_PATH.name))
        self.assertIsInstance(index, faiss.IndexFlatIP)
        self.assertEqual(index.ntotal, len(rows))
        np.testing.assert_array_equal(index.reconstruct_n(0, index.ntotal),
                                      np.concatenate([self.second_vectors, self.first_vectors, third_vectors]))
        self.assertEqual(self.source_bytes(), previous)
        self.assertEqual(json.loads((self.output / script.I2T_KB_MANIFEST_PATH.name).read_text()), self.manifest)
        self.assertEqual({path.name for path in self.output.iterdir()},
                         {script.I2T_KB_METADATA_PATH.name, script.I2T_KB_FAISS_INDEX_PATH.name,
                          script.I2T_KB_MANIFEST_PATH.name})

    def test_existing_output_is_not_overwritten(self):
        self.output.mkdir()
        marker = self.output / 'keep.txt'
        marker.write_text('keep')
        with self.assertRaises(FileExistsError):
            self.merge()
        self.assertEqual(marker.read_text(), 'keep')

    def test_overlapping_image_ids_are_rejected(self):
        self.write_kb(self.second, [dict(self.second_rows[0], imgid=1)], self.second_vectors)
        with self.assertRaisesRegex(ValueError, 'share imgid'):
            self.merge()
        self.assertFalse(self.output.exists())

    def test_schema_and_manifest_mismatches_are_rejected(self):
        path = self.second / script.I2T_KB_MANIFEST_PATH.name
        path.write_text(json.dumps(dict(self.manifest, revision='other')))
        with self.assertRaisesRegex(ValueError, 'manifests differ'):
            self.merge()
        self.write_kb(self.second, self.second_rows, self.second_vectors)
        path = self.second / script.I2T_KB_METADATA_PATH.name
        table = pq.read_table(path).append_column('extra', pa.array([1]))
        pq.write_table(table, path)
        with self.assertRaisesRegex(ValueError, 'schemas differ'):
            self.merge()
        self.assertFalse(self.output.exists())

    def test_incompatible_indices_do_not_publish_output_or_change_sources(self):
        cases = [
            (faiss.IndexFlatL2(2), self.second_vectors, 'IndexFlatIP'),
            (faiss.IndexFlatIP(2), np.empty((0, 2), dtype=np.float32), 'row counts differ'),
            (faiss.IndexFlatIP(3), np.array([[1., 0., 0.]], dtype=np.float32), 'dimensions differ'),
            (faiss.IndexFlatIP(2), np.array([[np.nan, 0.]], dtype=np.float32), 'nonfinite'),
        ]
        for index, vectors, message in cases:
            with self.subTest(message=message):
                index.add(vectors)
                faiss.write_index(index, str(self.second / script.I2T_KB_FAISS_INDEX_PATH.name))
                previous = self.source_bytes()
                with self.assertRaisesRegex(ValueError, message):
                    self.merge()
                self.assertFalse(self.output.exists())
                self.assertEqual(self.source_bytes(), previous)
                self.assertFalse(list(self.root.glob('.merged.*')))

    def test_duplicate_sources_and_missing_files_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'at least two'):
            script.merge_kbs([self.first], self.output)
        with self.assertRaisesRegex(ValueError, 'distinct'):
            script.merge_kbs([self.first, self.first], self.output)
        (self.second / script.I2T_KB_FAISS_INDEX_PATH.name).unlink()
        with self.assertRaises(FileNotFoundError):
            self.merge()
        self.assertFalse(self.output.exists())

    def test_empty_sources_are_handled(self):
        empty_vectors = np.empty((0, 2), dtype=np.float32)
        self.write_kb(self.second, [], empty_vectors)
        self.merge()
        index = faiss.read_index(str(self.output / script.I2T_KB_FAISS_INDEX_PATH.name))
        np.testing.assert_array_equal(index.reconstruct_n(0, index.ntotal), self.first_vectors)
        self.write_kb(self.first, [], empty_vectors)
        with self.assertRaisesRegex(ValueError, 'no captions'):
            script.merge_kbs([self.first, self.second], self.root / 'empty')

    def test_failed_write_keeps_source_kbs_and_cleans_scratch_files(self):
        previous = self.source_bytes()
        with patch.object(script.faiss, 'write_index', side_effect=OSError('write failed')), \
                self.assertRaisesRegex(OSError, 'write failed'):
            self.merge()
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob('.merged.*')))
        self.assertEqual(self.source_bytes(), previous)


if __name__ == '__main__':
    unittest.main()
