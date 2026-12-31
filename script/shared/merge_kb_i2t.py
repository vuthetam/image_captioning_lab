"""Merge disjoint caption KBs in source order without encoding captions again.

All sources must use the same retrieval encoder and graph-extraction settings.
The output directory must not exist. Source KBs are opened read-only.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import faiss
import numpy as np
import pyarrow.parquet as pq

from src.shared.config import I2T_KB_FAISS_INDEX_PATH, I2T_KB_MANIFEST_PATH, I2T_KB_METADATA_PATH


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dirs', nargs='+', type=Path, required=True,
                        help='At least two source KB directories, in the order to concatenate.')
    parser.add_argument('--output-dir', type=Path, required=True, help='New merged KB directory.')
    return parser.parse_args(argv)


def merge_kbs(source_dirs, output_dir):
    source_dirs = [Path(path).resolve() for path in source_dirs]
    output_dir = Path(output_dir).resolve()
    if len(source_dirs) < 2:
        raise ValueError('Provide at least two source KB directories.')
    if len(set(source_dirs)) != len(source_dirs):
        raise ValueError('Source KB directories must be distinct.')
    if output_dir.exists():
        raise FileExistsError(f'Output directory already exists: {output_dir}')
    # Check source files and settings before creating the output.
    sources = []
    schema, manifest = None, None
    for directory in source_dirs:
        metadata_path = directory / I2T_KB_METADATA_PATH.name
        index_path = directory / I2T_KB_FAISS_INDEX_PATH.name
        manifest_path = directory / I2T_KB_MANIFEST_PATH.name
        for path in (metadata_path, index_path, manifest_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        current_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest is not None and current_manifest != manifest:
            raise ValueError(f'Source manifests differ: {manifest_path}')
        manifest = current_manifest
        with pq.ParquetFile(metadata_path) as parquet:
            if not {'imgid', 'caption'}.issubset(parquet.schema_arrow.names):
                raise ValueError(f'Metadata must contain imgid and caption: {metadata_path}')
            if schema is not None and not parquet.schema_arrow.equals(schema, check_metadata=False):
                raise ValueError(f'Metadata schemas differ: {metadata_path}')
            schema = parquet.schema_arrow
            sources.append((metadata_path, index_path, parquet.metadata.num_rows))
    total_rows = sum(rows for _, _, rows in sources)
    if total_rows == 0:
        raise ValueError('Source KBs contain no captions.')

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.{output_dir.name}.', dir=output_dir.parent) as temporary:
        pending = Path(temporary)
        merged, seen_imgids = None, set()
        with pq.ParquetWriter(pending / I2T_KB_METADATA_PATH.name, schema) as writer:
            for metadata_path, index_path, rows in sources:
                imgids = set()
                with pq.ParquetFile(metadata_path) as parquet:
                    for batch in parquet.iter_batches(batch_size=1024):
                        imgids.update(batch.column('imgid').to_pylist())
                        writer.write_batch(batch)
                if seen_imgids.intersection(imgids):
                    raise ValueError(f'Source KBs share imgid values: {metadata_path}')
                seen_imgids.update(imgids)

                index = faiss.read_index(str(index_path))
                if not isinstance(index, faiss.IndexFlatIP):
                    raise ValueError(f'Expected IndexFlatIP: {index_path}')
                if index.ntotal != rows:
                    raise ValueError(f'Index and metadata row counts differ: {index_path}')
                if merged is not None and index.d != merged.d:
                    raise ValueError(f'Index dimensions differ: {index_path}')
                for start in range(0, index.ntotal, 8192):
                    vectors = index.reconstruct_n(start, min(8192, index.ntotal - start))
                    if not np.isfinite(vectors).all():
                        raise ValueError(f'Index contains nonfinite vectors: {index_path}')
                if merged is None:
                    merged = index
                else:
                    merged.merge_from(index)
                print(f'Added {metadata_path.parent.name}: {rows:,} records')
                del index

        if merged.ntotal != total_rows:
            raise ValueError('Merged index and metadata row counts differ.')
        faiss.write_index(merged, str(pending / I2T_KB_FAISS_INDEX_PATH.name))
        shutil.copyfile(source_dirs[0] / I2T_KB_MANIFEST_PATH.name, pending / I2T_KB_MANIFEST_PATH.name)
        if output_dir.exists():
            raise FileExistsError(f'Output directory already exists: {output_dir}')
        pending.rename(output_dir)
    print(f'Saved merged KB: {output_dir}; sources={len(sources)}; records={total_rows:,}')
    return output_dir


def main(argv=None):
    args = parse_args(argv)
    merge_kbs(args.source_dirs, args.output_dir)


if __name__ == '__main__':
    main()
