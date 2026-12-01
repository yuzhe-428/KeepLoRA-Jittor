"""Extract Caltech101 classification images and reproduce the KeepLoRA MTIL train/test split."""
import argparse
import ast
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
from zipfile import ZipFile

from PIL import Image
import torch


HERE = Path(__file__).resolve().parent
ARCHIVE_BYTES = 137414764
ARCHIVE_SHA = "331234750fc7f77520e50d9565e8b6907b03565e30320da1401130db08c61f91"
ARCHIVE_MD5 = "3138e1922a9193bfa496528edbbc45d0"
OFFICIAL_URL = "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1"


def human_names(path):
    tree = ast.parse(path.read_text(encoding="utf8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Caltech101")
    for n in ast.walk(cls):
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.List) and isinstance(n.targets[0], ast.Attribute):
            if n.targets[0].attr == "classnames":
                names = ast.literal_eval(n.value)
                if len(names) == 101:
                    return [s.replace("_", " ") for s in names]
    raise ValueError("Missing KeepLoRA class vocabulary")


def images_from_archive(path):
    if path.stat().st_size != ARCHIVE_BYTES:
        raise ValueError(f"Expected {ARCHIVE_BYTES} bytes")
    payload = path.read_bytes()
    if hashlib.md5(payload).hexdigest() != ARCHIVE_MD5 or hashlib.sha256(payload).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Unexpected official archive digest")
    with ZipFile(io.BytesIO(payload)) as archive:
        name = next(n for n in archive.namelist() if PurePosixPath(n).name == "101_ObjectCategories.tar.gz")
        compressed = archive.read(name)
    del payload
    tar_md5 = hashlib.md5(compressed).hexdigest()
    if tar_md5 != "b224c7392d521a49829488ab0f1120d9":
        raise ValueError(f"Unexpected TorchVision image archive digest {tar_md5}")
    images = {}
    with tarfile.open(fileobj=io.BytesIO(compressed), mode="r|gz") as tar:
        for member in tar:
            parts = PurePosixPath(member.name).parts
            if not member.isfile() or len(parts) != 3 or parts[0] != "101_ObjectCategories":
                continue
            _, category, filename = parts
            if not re.fullmatch(r"[A-Za-z0-9_]+", category) or not re.fullmatch(r"image_[0-9]{4}\.jpg", filename):
                continue
            file_id = f"{category}/{filename}"
            if file_id in images:
                raise ValueError(f"Duplicate {file_id}")
            data = tar.extractfile(member).read()
            digest = hashlib.sha256(data).hexdigest()
            target = HERE / "caltech101/101_ObjectCategories" / category / filename
            target.parent.mkdir(exist_ok=True, parents=True)
            if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                tmp = target.with_suffix(".jpg.tmp")
                tmp.write_bytes(data)
                os.replace(tmp, target)
            with Image.open(io.BytesIO(data)) as im:
                im.load()
            if category != "BACKGROUND_Google":
                images[file_id] = {"id": file_id, "path": target.relative_to(HERE).as_posix(), "image_sha256": digest}
    return images, tar_md5


def main(args):
    images, tar_md5 = images_from_archive(args.archive)
    counts = Counter(k.split("/")[0] for k in images)
    classes = human_names(args.source / "MTIL_datasets/collections.py")
    if len(images) != 8677 or len(counts) != 101:
        raise ValueError(f"Unexpected totals: {len(images)} images, {len(counts)} classes")
    folders = sorted(counts)
    rows = []
    for label, folder in enumerate(folders):
        for i in range(1, counts[folder] + 1):
            row = images[f"{folder}/image_{i:04d}.jpg"]
            row.update({"label": label, "source_index": len(rows)})
            rows.append(row)
    n_train = int(0.8 * len(rows))
    n_test = len(rows) - n_train
    train, test = torch.utils.data.random_split(range(len(rows)), (n_train,n_test),
                                                generator=torch.Generator().manual_seed(42))
    perm = torch.randperm(len(rows), generator=torch.Generator().manual_seed(42)).tolist()
    if train.indices + test.indices != perm or len(set(perm)) != len(rows):
        raise ValueError("Unexpected split order")
    prompts = [f"a photo of a {c}." for c in classes]
    manifest = {"name": "Caltech101", "classes": classes, "prompts": prompts, "category_folders": folders,
                "train": [rows[i] for i in train.indices], "test": [rows[i] for i in test.indices],
                "metadata": {"source": OFFICIAL_URL, "archive_sha256": ARCHIVE_SHA, "archive_md5": ARCHIVE_MD5,
                    "image_tar_md5": tar_md5, "source_rows": len(rows), "train_count": n_train, "test_count": n_test,
                    "seed": 42, "version": "KeepLoRA v1 a17f9c24a4d31593a3792d0db447f5782cdc27e3",
                    "torch": str(torch.__version__), "target_type":"category", "excluded_class":"BACKGROUND_Google",
                    "loader": "https://github.com/pytorch/vision/blob/v0.21.0/torchvision/datasets/caltech.py"}}
    output = HERE / "domain.json"
    tmp = output.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    os.replace(tmp, output)
    print(f"{len(classes)} classes, {n_train} train, {n_test} test; manifest sha256={hashlib.sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    main(parser.parse_args())
