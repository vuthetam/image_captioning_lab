"""Build or extend caption metadata with FACTUAL graphs and SimpleNLG phrases."""
import argparse
from contextlib import contextmanager
import json
import logging
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from huggingface_hub import model_info
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from accelerate import PartialState
from filelock import FileLock
from tqdm.auto import tqdm
from src.shared.config import (
    I2T_KB_MANIFEST_PATH,
    I2T_KB_METADATA_PATH,
    SCENE_GRAPH_BATCH_SIZE,
    SCENE_GRAPH_MODEL,
    TRAIN_DF_PATH,
)
from src.shared.knowledge_graph import CheckedParser, GraphLinearizer

# Fixed extraction protocol, independent of the caption decoder's beam settings.
PARSING_OPTIONS = dict(beam_size=2, max_input_len=128, max_output_len=256)
logger = logging.getLogger(__name__)


class _SharedErrorLogHandler(logging.FileHandler):
    """Append complete log records safely when multiple GPU ranks share a file."""

    def __init__(self, path):
        super().__init__(path, mode='a', encoding='utf-8')
        self.file_lock = FileLock(f'{self.baseFilename}.lock')

    def emit(self, record):
        with self.file_lock:
            super().emit(record)


@contextmanager
def _capture_error_log(path):
    handler = _SharedErrorLogHandler(path)
    handler.setLevel(logging.WARNING)
    handler.setFormatter(logging.Formatter(
        '%(asctime)s [pid %(process)d] %(levelname)s %(name)s: %(message)s'
    ))
    loggers = (logger, logging.getLogger('src.shared.knowledge_graph'))
    for target in loggers:
        target.addHandler(handler)
    try:
        yield
    finally:
        for target in loggers:
            target.removeHandler(handler)
        handler.close()


def parse_build_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('overwrite', 'append'), default='overwrite',
                        help='Build from scratch (default), or retain source metadata and add new records.')
    parser.add_argument('--source-dir', type=Path, help='Existing KB directory; required for append.')
    parser.add_argument('--output-dir', type=Path,
                        help='Output metadata directory (default: KB_NAME and configured paths).')
    parser.add_argument('--input-path', type=Path, default=TRAIN_DF_PATH,
                        help='Parquet captions to process (default: TRAIN_DF_PATH).')
    args = parser.parse_args(argv)
    if args.mode == 'append' and args.source_dir is None:
        parser.error('--source-dir is required with --mode append.')
    if args.mode == 'overwrite' and args.source_dir is not None:
        parser.error('--source-dir is only used with --mode append.')
    return args


def metadata_schema():
    strings = pa.list_(pa.string())
    attribute = pa.struct([('object', pa.string()), ('attribute', pa.string())])
    triplet = pa.struct([(k, pa.string()) for k in ('subject', 'predicate', 'object', 'voice')])
    return pa.schema([
        ('imgid', pa.int64()),
        ('filepath', pa.string()), ('filename', pa.string()),
        ('caption', pa.string()), ('tokens', strings), ('objects', strings),
        ('attributes', pa.list_(attribute)), ('triplets', pa.list_(triplet)),
        ('object_texts', strings),
        ('attribute_texts', strings), ('triplet_texts', strings),
    ])


def resolve_model_revision(manifest_path, source_manifest_path=None):
    """Reuse the recorded model commit across builds, or pin current HEAD."""
    manifest_path = Path(manifest_path)
    revision = None
    previous_path = Path(source_manifest_path) if source_manifest_path is not None else manifest_path
    if previous_path.is_file():
        manifest = json.loads(previous_path.read_text(encoding='utf-8'))
        if source_manifest_path is not None and manifest.get('model') != SCENE_GRAPH_MODEL:
            raise ValueError('Source KB scene graph model differs from SCENE_GRAPH_MODEL.')
        if manifest.get('model') == SCENE_GRAPH_MODEL:
            revision = manifest.get('revision')
    if not revision:
        try:
            revision = model_info(SCENE_GRAPH_MODEL).sha
        except Exception:
            revision = None
    manifest = {'model': SCENE_GRAPH_MODEL, 'revision': revision}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return revision


def filter_new_captions(df, cap_col, source_metadata_path=None):
    """Skip repeated image/caption records, preserving distinct images/captions."""
    columns = ['imgid', 'filepath', 'filename', 'caption']
    seen = set()
    if source_metadata_path is not None:
        with pq.ParquetFile(source_metadata_path) as parquet:
            seen = {tuple(row[column] for column in columns)
                    for batch in parquet.iter_batches(columns=columns)
                    for row in batch.to_pylist()}
    keep = []
    for position, row in enumerate(df.to_dict('records')):
        key = (int(row['imgid']), str(row.get('filepath', '')),
               str(row.get('filename', '')), row[cap_col])
        if key not in seen:
            seen.add(key)
            keep.append(position)
    return df.iloc[keep].reset_index(drop=True)


def build_metadata(train_df_path, metadata_path, revision, device,
                   shard_index=0, num_shards=1, batch_size=256,
                   source_metadata_path=None):
    """Extract and linearize captions for one data shard, streaming to a Parquet file.

    When num_shards > 1 (multi-GPU), each rank writes its own temporary shard file
    which is later merged by merge_shards() on rank 0.
    """
    if num_shards < 1 or not 0 <= shard_index < num_shards or batch_size < 1:
        raise ValueError('Invalid shard settings or batch size.')
    df = pd.read_parquet(train_df_path).reset_index(drop=True)
    cap_col = 'caption' if 'caption' in df else 'raw'
    required = {'imgid', 'tokens', cap_col}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing training columns: {sorted(required - set(df.columns))}')
    if df.empty or any(not isinstance(s, str) or not s.strip() for s in df[cap_col]):
        raise ValueError('Training captions must be nonempty strings.')
    df = filter_new_captions(df, cap_col, source_metadata_path)
    df_shard = df.iloc[shard_index::num_shards].reset_index(drop=True)
    # A repeated append or an empty rank must not load the graph model.
    parser = CheckedParser(SCENE_GRAPH_MODEL, device, revision) if len(df_shard) else None
    linearizer = GraphLinearizer() if len(df_shard) else None
    schema = metadata_schema()
    suffix = f'.shard{shard_index}.tmp.parquet' if num_shards > 1 else '.tmp.parquet'
    pending = metadata_path.with_suffix(suffix)
    skipped = 0
    try:
        with _capture_error_log(metadata_path.with_suffix('.errors.log')), \
                pq.ParquetWriter(pending, schema) as writer:
            for start in tqdm(range(0, len(df_shard), batch_size),
                              desc=f'Building scene graphs [shard {shard_index}/{num_shards}]',
                              leave=False, disable=shard_index != 0):
                stop = min(start + batch_size, len(df_shard))
                captions = df_shard.iloc[start:stop][cap_col].tolist()
                graphs = parser.parse(captions, return_text=False, filter_factual_chars=False,
                                      batch_size=SCENE_GRAPH_BATCH_SIZE, **PARSING_OPTIONS)
                if len(graphs) != len(captions):
                    raise ValueError('FACTUAL did not return one graph per caption.')
                rows = []
                for position, graph in enumerate(graphs, start):
                    original = df_shard.iloc[position]
                    try:
                        if graph is None:
                            raise ValueError('FACTUAL output was rejected; see parser warning.')
                        normalized = linearizer.normalize(graph)
                        if not normalized['objects']:
                            raise ValueError('FACTUAL returned an empty graph.')
                    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
                        logger.warning(
                            'Skipping caption [shard %d/%d, row %d, imgid=%s]: %s; caption=%r',
                            shard_index, num_shards, position, original['imgid'], error, original[cap_col],
                        )
                        skipped += 1
                        continue
                    rows.append({
                        'imgid': int(original['imgid']),
                        'filepath': str(original.get('filepath', '')),
                        'filename': str(original.get('filename', '')),
                        'caption': original[cap_col], 'tokens': list(original['tokens']),
                        **normalized,
                    })
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
            if skipped:
                logger.warning('Skipped %d/%d captions in shard %d/%d.',
                               skipped, len(df_shard), shard_index, num_shards)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise
    return pending


def merge_shards(num_shards, metadata_path, output_path, source_metadata_path=None):
    """Stream the unchanged old prefix, then rank shards, into one new file."""
    shard_paths = ([metadata_path.with_suffix('.tmp.parquet')] if num_shards == 1 else [
        metadata_path.with_suffix(f'.shard{i}.tmp.parquet') for i in range(num_shards)
    ])
    paths = ([source_metadata_path] if source_metadata_path is not None else []) + shard_paths
    schema = metadata_schema()
    try:
        with pq.ParquetWriter(output_path, schema) as writer:
            for path in paths:
                with pq.ParquetFile(path) as parquet:
                    for batch in parquet.iter_batches(batch_size=1024):
                        writer.write_table(pa.Table.from_batches([batch]).cast(schema))
    except BaseException:
        output_path.unlink(missing_ok=True)
        raise
    for p in shard_paths:
        p.unlink(missing_ok=True)


def main(argv=None):
    args = parse_build_args(argv)
    metadata_path = (args.output_dir / I2T_KB_METADATA_PATH.name
                     if args.output_dir is not None else I2T_KB_METADATA_PATH)
    manifest_path = (args.output_dir / I2T_KB_MANIFEST_PATH.name
                     if args.output_dir is not None else I2T_KB_MANIFEST_PATH)
    source_meta_path = args.source_dir / I2T_KB_METADATA_PATH.name if args.mode == 'append' else None
    source_manifest_path = args.source_dir / manifest_path.name if args.mode == 'append' else None
    state = PartialState()
    device = str(state.device)

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    # Only rank 0 resolves (and writes) the manifest to avoid race conditions.
    if state.is_main_process:
        revision = resolve_model_revision(
            manifest_path=manifest_path,
            source_manifest_path=source_manifest_path,
        )
    state.wait_for_everyone()
    revision = json.loads(manifest_path.read_text(encoding='utf-8'))['revision']

    print(f'[rank {state.process_index}] FACTUAL={SCENE_GRAPH_MODEL}@{revision}; device={device}')
    if state.is_main_process:
        print(f'Caption error log: {metadata_path.with_suffix(".errors.log")}')

    build_metadata(
        args.input_path, metadata_path, revision, device,
        shard_index=state.process_index, num_shards=state.num_processes,
        source_metadata_path=source_meta_path,
    )

    state.wait_for_everyone()

    if state.is_main_process:
        # Every rank has closed its log handler before reaching this barrier.
        Path(f'{metadata_path.with_suffix(".errors.log")}.lock').unlink(missing_ok=True)
        pending_meta = metadata_path.with_suffix('.merged.tmp.parquet')
        merge_shards(state.num_processes, metadata_path, pending_meta,
                     source_metadata_path=source_meta_path)
        pending_meta.replace(metadata_path)
        print(f'Saved metadata ({args.mode}): {metadata_path}; run build_kb_i2t_index.py next.')
    state.wait_for_everyone()


if __name__ == '__main__':
    main()
