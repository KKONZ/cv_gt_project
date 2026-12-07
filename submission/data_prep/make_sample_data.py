"""One-off dev utility: curate a small SVHN sample for local testing.

Pulls the first N images from train.tar.gz / test.tar.gz plus their
ground-truth bounding boxes from digitStruct.mat, and writes them into
data/sample_<split>/.
"""

import argparse
import json
import tarfile
import tempfile
from pathlib import Path

import h5py


def extract_images(tar_path, split, count, out_dir):
    """Extract the first `count` images of a split in one sequential pass.

    Args:
        tar_path: Path to the SVHN .tar.gz archive.
        split: "train" or "test".
        count: Number of images to extract.
        out_dir: Directory to extract images into.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = {f"{split}/{i}.png" for i in range(1, count + 1)}
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar:
            if member.name in wanted:
                wanted.discard(member.name)
                member.name = Path(member.name).name
                tar.extract(member, path=out_dir)
                if not wanted:
                    break


def read_name(f, ds, i):
    """Read the i-th image filename out of an h5py digitStruct dataset.

    Args:
        f: Open h5py File.
        ds: The "digitStruct" group.
        i: Index into the struct.

    Returns:
        Filename string.
    """
    ref = ds["name"][i][0]
    return "".join(chr(c) for c in f[ref][()].flatten())


def read_bbox(f, ds, i):
    """Read the i-th bounding-box annotation out of an h5py digitStruct dataset.

    Args:
        f: Open h5py File.
        ds: The "digitStruct" group.
        i: Index into the struct.

    Returns:
        Dict with label/left/top/width/height lists.
    """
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
    """Extract a sample of images plus their annotations from an SVHN archive.

    Args:
        tar_path: Path to the SVHN .tar.gz archive.
        split: "train" or "test".
        count: Number of images to extract.
        out_dir: Output directory for images/ + digitStruct.json.
    """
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
    base = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-tar", default=base / "data" / "raw" / "train.tar.gz",
                         help="Path to SVHN train.tar.gz (download from "
                              "http://ufldl.stanford.edu/housenumbers/train.tar.gz). "
                              "Defaults to data/raw/train.tar.gz under the project root.")
    parser.add_argument("--test-tar", default=base / "data" / "raw" / "test.tar.gz",
                         help="Path to SVHN test.tar.gz, same source as above.")
    parser.add_argument("--n-train", type=int, default=650, help="Number of training images to sample")
    parser.add_argument("--n-test", type=int, default=130, help="Number of test images to sample")
    parser.add_argument("--out-dir", default=base / "data")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    curate_sample(args.train_tar, "train", args.n_train, out_dir / "sample_train")
    curate_sample(args.test_tar, "test", args.n_test, out_dir / "sample_test")
