"""Check local MTIL raw files, checksums and author dataset-relative paths without accessing a server."""
import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
# Split definitions come from v1 MTIL/MTIL_datasets/collections.py.
# Fields: domain, class count, train/test image counts, split, directory, required relative paths, historical download id.
DOMAINS = [
    ("Aircraft", 100, 3334, 3333, "train/test", "fgvc-aircraft-2013b/data", ["images", "variants.txt", "images_variant_train.txt", "images_variant_test.txt"], "aircraft"),
    ("Caltech101", 101, 6941, 1736, "random_split(0.8, seed=42)", "caltech101", ["101_ObjectCategories"], "caltech101"),
    ("CIFAR100", 100, 50000, 10000, "train/test", "cifar-100-python", ["train", "meta", "test"], None),
    ("DTD", 47, 1880, 1880, "partition=1, train/test", "dtd/dtd", ["images", "labels/train1.txt", "labels/test1.txt"], "dtd"),
    ("EuroSAT", 10, 21600, 5400, "random_split(0.8, seed=42)", "eurosat/2750", ["AnnualCrop", "River", "SeaLake"], "eurosat"),
    ("Flowers", 102, 1020, 6149, "train/test", "flowers-102", ["jpg", "imagelabels.mat", "setid.mat"], "oxford_flowers"),
    ("Food", 101, 75750, 25250, "train/test", "food-101", ["images", "meta/train.json", "meta/test.json"], "food101"),
    ("MNIST", 10, 60000, 10000, "train/test", "MNIST/raw", ["train-images-idx3-ubyte", "train-labels-idx1-ubyte", "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"], "mnist_t10k-images-idx3-ubyte.gz"),
    ("OxfordPet", 37, 3680, 3669, "trainval/test", "oxford-iiit-pet", ["images", "annotations/trainval.txt", "annotations/test.txt"], "oxford_pets"),
    ("StanfordCars", 196, 8144, 8041, "train/test", "stanford_cars", ["cars_train", "cars_test", "devkit/cars_meta.mat", "devkit/cars_train_annos.mat", "cars_test_annos_withlabels.mat"], "stanford_cars"),
    ("SUN397", 397, 87003, 21751, "random_split(0.8, seed=42)", "SUN397", ["ClassName.txt", "a", "y"], "sun397"),
]
HASHES = {
    "ViT-B-16.pt": "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f",
    "meta": "a5d4786345c961390f865e93b434dbd5c6904ce880667e0cb888c97d449f28b9",
    "train": "735e79b04f092ca3d2e6d07f368c0a7d70d48c48d28865950cc24454cf45129b",
    "test": "4b67687d9933c4db8f0831104447f15b93774f4f464bd0516f0f0f2ac83b7864",
    "train-images-idx3-ubyte": "ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db",
    "train-labels-idx1-ubyte": "65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5",
    "t10k-images-idx3-ubyte": "0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7",
    "t10k-labels-idx1-ubyte": "ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2",
}


def verify(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    digest = h.hexdigest()
    if digest != HASHES[path.name]:
        raise ValueError(f"Checksum mismatch: {path}")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest}


def audit(args):
    report = {"candidate_roots": [str(p) for p in args.root], "weights": verify(args.weights), "domains": []}
    for name, classes, n_train, n_test, split, layout, markers, receipt_name in DOMAINS:
        candidates = [r / layout for r in args.root]
        if name == "CIFAR100":
            candidates.insert(0, args.cifar)
        if name == "MNIST":
            candidates.insert(0, args.mnist)
        entries = [{"location": str(p), "missing": [m for m in markers if not (p / m).exists()]}
                   for p in candidates if p is not None and p.is_dir()]
        ready = next((Path(e["location"]) for e in entries if not e["missing"]), None)
        row = {"dataset": name, "classes": classes, "expected_train": n_train, "expected_test": n_test,
               "split": split, "author_layout": layout, "required": markers, "directories_found": entries,
               "status": "layout_detected" if ready else "raw_files_not_located"}
        if ready and name in ("CIFAR100", "MNIST"):
            row["verified_files"] = [verify(ready / p) for p in markers]
            row["status"] = "train_and_test_hash_verified"
        if ready and name == "Aircraft":
            class_names = set((ready/"variants.txt").read_text(encoding="utf8").splitlines())
            assert len(class_names) == classes
            splits = {}
            for split, count in (("train", n_train), ("test", n_test)):
                items = [s.split(" ", 1) for s in (ready/f"images_variant_{split}.txt").read_text(encoding="utf8").splitlines()]
                ids = {i for i, _ in items}
                assert len(items) == len(ids) == count
                assert all(label in class_names and (ready/"images"/(i+".jpg")).is_file() for i, label in items)
                splits[split] = ids
            assert not splits["train"].intersection(splits["test"])
            row["status"] = "train_and_test_labels_and_files_verified"
        if ready and name == "Caltech101":
            domain = ready.parent / "domain.json"
            evidence = ready.parent / "torchvision_verification.json"
            if domain.is_file() and evidence.is_file():
                result = json.loads(evidence.read_text(encoding="utf8"))
                assert result["domain_sha256"] == hashlib.sha256(domain.read_bytes()).hexdigest()
                assert result["train"]["matching_rows"] == n_train and result["test"]["matching_rows"] == n_test
                row.update(status="all_rows_matched_author_torchvision", domain_manifest_sha256=result["domain_sha256"])
        if receipt_name and args.receipts:
            receipt_path = args.receipts / (receipt_name + ".ready.json")
            if receipt_path.is_file():
                prior = json.loads(receipt_path.read_text(encoding="utf8"))
                row["recorded_archive"] = {k: prior.get(k) for k in ("url", "sha256", "bytes")}
                row["recorded_archive"]["present_at_recorded_path"] = Path(prior["path"]).is_file()
        report["domains"].append(row)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    for row in report["domains"]:
        print(row["dataset"], row["expected_train"], row["expected_test"], row["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", default=[])
    for key in ("receipts", "cifar", "mnist"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "data_inventory.json")
    audit(parser.parse_args())
