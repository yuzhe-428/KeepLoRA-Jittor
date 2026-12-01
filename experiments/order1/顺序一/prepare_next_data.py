"""Prepare one KeepLoRA MTIL image domain from an existing local tree or the registered public dataset."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
DATA = {
    "DTD": ("DTD", "dtd", 47, 1880, 1880),
    "EuroSAT": ("EuroSAT", "eurosat", 10, 21600, 5400),
    "Flowers": ("Flowers102", "flowers-102", 102, 1020, 6149),
    "Food": ("Food101", "food-101", 101, 75750, 25250),
    "OxfordPet": ("OxfordIIITPet", "oxford-iiit-pet", 37, 3680, 3669),
    "StanfordCars": ("StanfordCars", "stanford_cars", 196, 8144, 8041),
    "SUN397": ("SUN397", "SUN397", 397, 87003, 21751),
}


def json_write(path, obj):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf8") as f:
        json.dump(obj, f, separators=(",",":"), ensure_ascii=False)
    os.replace(temp, path)


def load_upstream(directory):
    path = directory / "MTIL_datasets/collections.py"
    spec = importlib.util.spec_from_file_location("keeplora_collections", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def dataset_at(mod, domain, root, download):
    cls = DATA[domain][0]
    tv = getattr(mod.datasets, cls)
    def local_constructor(*pos, **kw):
        kw["download"] = download
        return tv(*pos, **kw)
    with patch.object(mod.datasets, cls, new=local_constructor):
        return getattr(mod, domain)(None, None, location=str(root), num_workers=0)


def check_cars_splits(domain):
    _, _, classes, ntrain, ntest = DATA["StanfordCars"]
    if len(domain.classnames) != classes:
        raise ValueError("Unexpected StanfordCars class vocabulary")
    for ds, n in ((domain.train_dataset, ntrain), (domain.test_dataset, ntest)):
        samples = ds._samples
        if (len(samples) != n or {int(y) for _, y in samples} != set(range(classes))
            or len({p for p, _ in samples}) != n or not all(Path(p).is_file() for p, _ in samples)):
            raise ValueError(f"Incomplete StanfordCars annotation/image split: expected {n}")


def choose_dataset(mod, args):
    layouts = DATA[args.name]
    output = args.output.resolve()
    raw = output / "raw"
    roots = [p.resolve() for p in args.data_root] + [raw]
    if args.name == "StanfordCars":
        roots.append(raw / "registered-mirror")
    errors = []
    for root in dict.fromkeys(roots):
        if not (root / layouts[1]).exists():
            continue
        try:
            candidate = dataset_at(mod, args.name, root, download=False)
            if args.name == "StanfordCars":
                check_cars_splits(candidate)
            return candidate, root
        except (FileNotFoundError, RuntimeError, ValueError) as err:
            errors.append(f"{root}: {err}")
    if args.name == "StanfordCars":
        from stanford_cars_archive import prepare
        root = prepare(raw, [p.resolve() for p in args.data_root], download=not args.local_only)
        candidate = dataset_at(mod, args.name, root, download=False)
        check_cars_splits(candidate)
        return candidate, root
    if args.local_only:
        detail = "; ".join(errors) or "registered layout not found"
        raise RuntimeError(f"{args.name}: {detail}. Supply --data-root containing {layouts[1]}.")
    raw.mkdir(parents=True, exist_ok=True)
    try:
        return dataset_at(mod, args.name, raw, download=True), raw
    except Exception as err:
        raise RuntimeError(f"{args.name}: TorchVision acquisition/loading at {raw} failed: {err}") from err


def visible_root(root, output):
    try:
        return Path(os.path.relpath(root, output))
    except ValueError:  # Separate Windows drive letters.
        link = output / "local-data"
        if not link.exists():
            try:
                link.symlink_to(root, target_is_directory=True)
            except OSError:
                # New junction to a read-only input; no source files are copied.
                command = ["powershell.exe", "-NoProfile", "-Command",
                           "New-Item -ItemType Junction -Path $env:KL_DATA_LINK -Target $env:KL_DATA_ROOT -ErrorAction Stop | Out-Null"]
                env = dict(os.environ, KL_DATA_LINK=str(link), KL_DATA_ROOT=str(root))
                subprocess.run(command, env=env, check=True)
        if not link.samefile(root):
            raise ValueError(f"Existing local-data does not point to {root}")
        return Path(link.name)


def unwrap(ds):
    from torch.utils.data import Subset
    if isinstance(ds, Subset):
        return ds.dataset, ds.indices
    return ds, range(len(ds))


def source_record(dataset, index):
    for key in ("samples", "_samples"):
        pairs = getattr(dataset, key, None)
        if pairs is not None:
            path, label = pairs[index]
            return Path(path), int(label)
    paths = getattr(dataset, "_image_files", None)
    if paths is None:
        paths = dataset._images
    return Path(paths[index]), int(dataset._labels[index])


def rows(ds, root, rel, classes, count):
    if len(ds) != count:
        raise ValueError(f"Wrong split length: {len(ds)} vs {count}")
    data, idx = unwrap(ds)
    records, labels_seen = [], set()
    for subset_row, source_index in enumerate(idx):
        source_index = int(source_index)
        path, label = source_record(data, source_index)
        original = path.relative_to(root)
        if not path.is_file() or not 0 <= label < classes:
            raise ValueError(f"Missing image or invalid label: {path}")
        if label not in labels_seen:
            im, y = ds[subset_row]
            im.load()
            if int(y) != label:
                raise ValueError("TorchVision dataset returned a different class label")
            labels_seen.add(label)
        records.append({"id": original.as_posix(), "path": (rel / original).as_posix(),
                        "label": label, "source_index": source_index})
    if len(labels_seen) != classes or len({r["id"] for r in records}) != len(records):
        raise ValueError("Expected all classes with unique image IDs")
    return records


def run(args):
    import torch
    import torchvision
    torch.set_num_threads(1)
    mod, source = load_upstream(args.source)
    name = args.name
    tv, layout, c, ntrain, ntest = DATA[name]
    assert hasattr(mod, name) and hasattr(mod.datasets, tv)
    if args.dry_run:
        print(json.dumps({"name":name, "layout":layout, "classes":c, "train":ntrain, "test":ntest,
                          "library":torchvision.__version__, "download_enabled":not args.local_only,
                          "output":str(args.output/"domain.json")}))
        return
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    domain, root = choose_dataset(mod, args)
    classes = domain.classnames
    if len(classes) != c:
        raise ValueError(f"{name}: expected {c} class names, received {len(classes)}")
    prompts = [domain.templates[0](word) for word in classes]
    rel = visible_root(root, args.output)
    train = rows(domain.train_dataset, root, rel, c, ntrain)
    test = rows(domain.test_dataset, root, rel, c, ntest)
    if {r["id"] for r in train}.intersection(r["id"] for r in test):
        raise ValueError("Overlapping training/test image IDs")
    manifest = {"name":name, "classes":classes, "prompts":prompts, "train":train, "test":test,
                "metadata":{"author_commit":"a17f9c24a4d31593a3792d0db447f5782cdc27e3",
                "source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
                "loader":tv, "dataset_root":rel.as_posix(), "torch":str(torch.__version__),
                "torchvision":str(torchvision.__version__), "train_count":ntrain, "test_count":ntest,
                "ordered_test_ids_sha256":hashlib.sha256("\n".join(r["id"] for r in test).encode()).hexdigest()}}
    if name == "StanfordCars" and root == args.output / "raw/registered-mirror" and (root/"registered_archive.json").is_file():
        from stanford_cars_archive import SHA256, SIZE, URL
        record = json.loads((root/"registered_archive.json").read_text(encoding="utf8"))
        if record != {"url":URL, "bytes":SIZE, "sha256":SHA256}:
            raise ValueError("Unrecognized StanfordCars mirror record")
        manifest["metadata"]["registered_archive"] = record
    out = args.output / "domain.json"
    json_write(out,manifest)
    print(f"{name}: {ntrain} train, {ntest} test, {c} classes; {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", choices=tuple(DATA), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data-root", action="append", default=[], type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    run(args)
