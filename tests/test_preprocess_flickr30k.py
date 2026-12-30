"""Flickr30k train captions for KB extension and unchanged grouped test references."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from script.shared import preprocess_flickr30k as script


def image(imgid, split, captions, **extra):
    return dict(imgid=imgid, split=split, filename=f'{imgid}.jpg',
                sentences=[dict(imgid=imgid, raw=caption, tokens=caption.lower().split())
                           for caption in captions], **extra)


class Flickr30kPreprocessTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.dataset_path = self.root / 'dataset_flickr30k.json'
        self.images = [image(0, 'train', ['A red dog.', 'A dog on grass.']),
                       image(1, 'val', ['Validation only.']),
                       image(2, 'test', ['A green tree.', 'A tree outside.']),
                       image(3, 'train', ['A dog on grass.'], filepath='images')]
        self.write_annotations()

    def write_annotations(self):
        self.dataset_path.write_text(json.dumps({'images': self.images}), encoding='utf-8')

    def test_train_has_one_row_per_caption_and_excludes_val_and_test(self):
        frame = script.build_train_dataframe(self.dataset_path)
        self.assertEqual(frame['imgid'].tolist(), [1_000_000, 1_000_000, 1_000_003])
        self.assertEqual(frame['original_imgid'].tolist(), [0, 0, 3])
        self.assertEqual(frame['raw'].tolist(), ['A red dog.', 'A dog on grass.', 'A dog on grass.'])
        self.assertEqual(frame['tokens'].tolist(), [['a', 'red', 'dog.'], ['a', 'dog', 'on', 'grass.'],
                                                  ['a', 'dog', 'on', 'grass.']])
        self.assertEqual(frame['filepath'].tolist(), ['', '', 'images'])
        self.assertEqual(set(frame['split']), {'train'})
        self.assertEqual(frame['filename'].tolist(), ['0.jpg', '0.jpg', '3.jpg'])

    def test_offset_is_configurable_and_does_not_change_test_ids(self):
        for offset in (0, 2_000_000):
            with self.subTest(offset=offset):
                frame = script.build_train_dataframe(self.dataset_path, imgid_offset=offset)
                self.assertEqual(frame['imgid'].tolist(), [offset, offset, offset + 3])
                test = script.build_test_dataframe(self.dataset_path)
                self.assertEqual(test.to_dict('records'), [dict(
                    imgid=2, filepath='', filename='2.jpg', split='test',
                    all_tokens=[['a', 'green', 'tree.'], ['a', 'tree', 'outside.']],
                    all_raws=['A green tree.', 'A tree outside.'],
                )])

    def test_cli_writes_separate_parquets_ready_for_kb_and_evaluation(self):
        train_path = self.root / 'custom/train_df.parquet'
        test_path = self.root / 'custom/test_df.parquet'
        with redirect_stdout(io.StringIO()):
            script.main(['--dataset-path', str(self.dataset_path), '--train-output-path', str(train_path),
                         '--test-output-path', str(test_path), '--train-imgid-offset', '2000000'])
        train = pd.read_parquet(train_path)
        test = pd.read_parquet(test_path)
        self.assertTrue({'imgid', 'tokens', 'raw', 'filepath', 'filename'}.issubset(train.columns))
        self.assertEqual(train['imgid'].tolist(), [2_000_000, 2_000_000, 2_000_003])
        self.assertEqual(test['imgid'].tolist(), [2])
        self.assertEqual(test['all_raws'].iloc[0].tolist(), ['A green tree.', 'A tree outside.'])

    def test_default_outputs_use_dataset_directory_and_leave_coco_untouched(self):
        coco = self.root / 'artifacts/split/mscoco/train_df.parquet'
        coco.parent.mkdir(parents=True)
        coco.write_bytes(b'existing COCO data')
        with patch.object(script, 'ROOT_DIR', self.root), redirect_stdout(io.StringIO()):
            script.main(['--dataset-path', str(self.dataset_path)])
        output_dir = self.root / 'artifacts/split/flickr30k'
        self.assertEqual({path.name for path in output_dir.iterdir()}, {'train_df.parquet', 'test_df.parquet'})
        self.assertEqual(len(pd.read_parquet(output_dir / 'train_df.parquet')), 3)
        self.assertEqual(pd.read_parquet(output_dir / 'test_df.parquet')['imgid'].tolist(), [2])
        self.assertEqual(coco.read_bytes(), b'existing COCO data')

    def test_cli_rejects_one_path_for_both_outputs_before_writing(self):
        output = self.root / 'same.parquet'
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            script.main(['--dataset-path', str(self.dataset_path), '--train-output-path', str(output),
                         '--test-output-path', str(output)])
        self.assertFalse(output.exists())

    def test_duplicate_train_images_and_missing_captions_are_rejected(self):
        for images in ([self.images[0], self.images[0]], [image(0, 'train', [])],
                       [image(2, 'test', ['Test only.'])]):
            with self.subTest(images=images):
                self.images = images
                self.write_annotations()
                with self.assertRaises(ValueError):
                    script.build_train_dataframe(self.dataset_path)


if __name__ == '__main__':
    unittest.main()
