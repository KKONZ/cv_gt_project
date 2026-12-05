"""One-off dev utility: curate a small SVHN sample for local testing.

Pulls the first N images from train.tar.gz / test.tar.gz plus their
ground-truth bounding boxes from digitStruct.mat, and writes them into
data/sample_<split>/. Intended to be run once by hand, not part of the
train/predict pipeline.
"""

import argparse
import json
import tarfile
import tempfile
from pathlib import Path

import h5py


def extract_images(tar_path, split, count, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        for i in range(1, count + 1):
            member = tar.getmember(f"{split}/{i}.png")
            member.name = f"{i}.png"
            tar.extract(member, path=out_dir)


def read_name(f, ds, i):
    ref = ds["name"][i][0]
    return "".join(chr(c) for c in f[ref][()].flatten())


def read_bbox(f, ds, i):
    item = f[ds["bbox"][i][0]]
    bbox = {}
    for key in ("label", "left", "top", "width", "height"):
        attr = item[key]
        if attr.shape[0] > 1:
            values = [f[attr[j, 0]][()][0, 0] for j in range(attr.shape[0])]
        else:
            values = [attr[()][0, 0]]
        bbox[key] = values
    return bbox


def curate_sample(tar_path, split, count, out_dir):
    extract_images(tar_path, split, count, out_dir / "images")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extract(tar.getmember(f"{split}/digitStruct.mat"), path=tmp)
        mat_path = tmp / split / "digitStruct.mat"

        annotations = {}
        with h5py.File(mat_path, "r") as f:
            ds = f["digitStruct"]
            for i in range(count):
                name = read_name(f, ds, i)
                annotations[name] = read_bbox(f, ds, i)

    with open(out_dir / "digitStruct.json", "w") as fh:
        json.dump(annotations, fh, indent=2)

    print(f"Wrote {count} images + annotations to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-tar", default=r"C:\Users\karlk\Downloads\train.tar.gz")
    parser.add_argument("--test-tar", default=r"C:\Users\karlk\Downloads\test.tar.gz")
    parser.add_argument("--n", type=int, default=20, help="Number of images to sample from each split")
    parser.add_argument("--out-dir", default=Path(__file__).resolve().parent.parent / "data")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    curate_sample(args.train_tar, "train", args.n, out_dir / "sample_train")
    curate_sample(args.test_tar, "test", args.n, out_dir / "sample_test")
