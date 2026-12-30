"""Create caption-level train and image-level test data from Flickr30k annotations."""

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_IMGID_OFFSET = 1_000_000


def build_train_dataframe(dataset_path: Path, imgid_offset: int = DEFAULT_TRAIN_IMGID_OFFSET) -> pd.DataFrame:
    with dataset_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    rows = []
    seen_imgids = set()
    for image in data["images"]:
        if image["split"] != "train":
            continue

        original_imgid = int(image["imgid"])
        if original_imgid in seen_imgids:
            raise ValueError(f"Train annotations contain duplicate imgid={original_imgid}.")
        seen_imgids.add(original_imgid)
        if not image["sentences"]:
            raise ValueError(f"Train image imgid={original_imgid} has no captions.")
        for sentence in image["sentences"]:
            rows.append({
                "imgid": original_imgid + imgid_offset,
                "original_imgid": original_imgid,
                "filepath": image.get("filepath", ""),
                "filename": image["filename"],
                "split": image["split"],
                "raw": sentence["raw"],
                "tokens": sentence["tokens"],
            })

    if not rows:
        raise ValueError("No train captions found in the Karpathy annotations.")
    return pd.DataFrame(rows)


def build_test_dataframe(dataset_path: Path) -> pd.DataFrame:
    with dataset_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    rows = []
    for image in data["images"]:
        if image["split"] != "test":
            continue

        sentences = image["sentences"]
        all_tokens = [sentence["tokens"] for sentence in sentences]
        all_raws = [sentence["raw"] for sentence in sentences]
        rows.append({
            "imgid": int(image["imgid"]),
            "filepath": image.get("filepath", ""),
            "filename": image["filename"],
            "split": image["split"],
            "all_tokens": all_tokens,
            "all_raws": all_raws,
        })

    if not rows:
        raise ValueError("No test images found in the Karpathy annotations.")

    test_df = pd.DataFrame(rows)
    if test_df["imgid"].duplicated().any():
        raise ValueError("Test annotations contain duplicate imgid values.")
    return test_df


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True, help="Path to dataset_flickr30k.json.")
    parser.add_argument("--train-output-path", type=Path,
                        default=ROOT_DIR / "artifacts" / "split" / "flickr30k" / "train_df.parquet",
                        help="Train output parquet path (default: artifacts/split/flickr30k/train_df.parquet).")
    parser.add_argument("--test-output-path", type=Path,
                        default=ROOT_DIR / "artifacts" / "split" / "flickr30k" / "test_df.parquet",
                        help="Test output parquet path (default: artifacts/split/flickr30k/test_df.parquet).")
    parser.add_argument("--train-imgid-offset", type=int, default=DEFAULT_TRAIN_IMGID_OFFSET,
                        help="Add to train imgids to avoid COCO collisions (default: 1000000); test IDs stay unchanged.")
    args = parser.parse_args(argv)
    if args.test_output_path.resolve() == args.train_output_path.resolve():
        parser.error("Train and test output paths must be different.")

    train_df = build_train_dataframe(args.dataset_path, args.train_imgid_offset)
    test_df = build_test_dataframe(args.dataset_path)
    args.train_output_path.parent.mkdir(parents=True, exist_ok=True)
    args.test_output_path.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(args.train_output_path, index=False)
    test_df.to_parquet(args.test_output_path, index=False)

    print(f"Flickr30k train: {train_df['imgid'].nunique():,} images; {len(train_df):,} captions; "
          f"imgid offset={args.train_imgid_offset}")
    print(f"Saved train: {args.train_output_path.resolve()}")
    total_captions = sum(len(captions) for captions in test_df["all_raws"])
    print(f"Flickr30k test: {len(test_df):,} images; {total_captions:,} reference captions")
    print(f"Saved test: {args.test_output_path.resolve()}")


if __name__ == "__main__":
    main()
