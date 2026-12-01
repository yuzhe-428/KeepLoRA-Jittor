"""Create portable complete training/test manifests for CIFAR-100 and MNIST with raw uint8 pixel arrays."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import struct

import numpy as np

from audit_datasets import verify


def idx(path):
    with path.open("rb") as f:
        magic = f.read(4)
        if magic[:3] != bytes([0, 0, 8]):
            raise ValueError(f"Invalid IDX header {path}")
        shape = struct.unpack(">" + "I" * magic[3], f.read(magic[3] * 4))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)


def array_file(path, pixels):
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, np.ascontiguousarray(pixels), allow_pickle=False)
        os.replace(tmp, path)
    saved = np.load(path, mmap_mode="r", allow_pickle=False)
    if saved.dtype != np.uint8 or not np.array_equal(saved, pixels):
        raise ValueError(f"Unexpected pixel bytes {path}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return {"file": path.name, "sha256": h.hexdigest(), "shape": list(saved.shape), "dtype":"uint8"}


def prepare(name, source, output, reference):
    dest = output / name
    dest.mkdir(parents=True, exist_ok=True)
    source_records, arrays = {}, {}
    if name == "CIFAR100":
        source_records["meta"] = verify(source / "meta")
        with (source / "meta").open("rb") as f:
            raw = pickle.load(f, encoding="bytes")
        classes = [word.decode("ascii").replace("_", " ") for word in raw[b"fine_label_names"]]
        prompts = [f"a photo of a {word}." for word in classes]
        expected = reference[:100]
    else:
        classes = [f"{i} - {word}" for i, word in enumerate("zero one two three four five six seven eight nine".split())]
        prompts = [f'a photo of the number: "{word}".' for word in classes]
        expected = reference[100:]
    if prompts != expected:
        raise ValueError(f"{name}: reference prompt mismatch")
    manifest = {"name": name, "classes": classes, "prompts": prompts}
    for split in ("train", "test"):
        if name == "CIFAR100":
            source_records[split] = verify(source / split)
            with (source / split).open("rb") as f:
                batch = pickle.load(f, encoding="bytes")
            pixels = batch[b"data"].reshape(-1,3,32,32).transpose(0,2,3,1)
            labels = batch[b"fine_labels"]
            expected_count = 50000 if split == "train" else 10000
        else:
            prefix = "train" if split == "train" else "t10k"
            a, b = prefix + "-images-idx3-ubyte", prefix + "-labels-idx1-ubyte"
            source_records[a], source_records[b] = verify(source / a), verify(source / b)
            pixels, labels = idx(source / a), idx(source / b)
            expected_count = 60000 if split == "train" else 10000
        if len(labels) != len(pixels) or len(labels) != expected_count or set(labels) != set(range(len(classes))):
            raise ValueError(f"{name}/{split}: input rows or labels disagree")
        image_file = dest / (split + ".npy")
        arrays[split] = array_file(image_file, pixels)
        manifest[split] = [{"id": f"{split}/{i}", "path": image_file.name, "label":int(y), "index": i}
                           for i, y in enumerate(labels)]
    manifest["metadata"] = {"source_files": source_records, "array_files":arrays,
                            "train_count":len(manifest["train"]), "test_count":len(manifest["test"]),
                            "image_mode":"RGB" if name == "CIFAR100" else "L",
                            "split":"official train/test in original order"}
    target = dest / "domain.json"
    temp = target.with_suffix(".tmp")
    with temp.open("w", encoding="utf8") as f:
        json.dump(manifest, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(temp, target)
    print(name, len(manifest["train"]), len(manifest["test"]), hashlib.sha256(target.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cifar", type=Path, required=True)
    parser.add_argument("--mnist", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ref = json.loads((Path(__file__).parent / "prompts.json").read_text(encoding="utf8"))
    prepare("CIFAR100", args.cifar, args.output, ref)
    prepare("MNIST", args.mnist, args.output, ref)
