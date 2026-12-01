"""Prepare a verified KeepLoRA Order-I domain on Linux using shared server data first."""
import argparse
import fcntl
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace


BASE = Path(__file__).resolve().parents[1]
ORDER = ("Caltech101", "CIFAR100", "DTD", "EuroSAT", "Flowers", "Food", "MNIST",
         "OxfordPet", "StanfordCars", "SUN397")
COUNT = {"Caltech101": (101,6941,1736), "CIFAR100": (100,50000,10000),
         "DTD": (47,1880,1880), "EuroSAT": (10,21600,5400), "Flowers": (102,1020,6149),
         "Food": (101,75750,25250), "MNIST": (10,60000,10000), "OxfordPet": (37,3680,3669),
         "StanfordCars": (196,8144,8041), "SUN397": (397,87003,21751)}
# Shared research trees sometimes omit TorchVision's outer directory.
LAYOUTS = {
    "DTD": ("dtd/dtd", ("dtd",), ("labels/train1.txt","labels/test1.txt","images")),
    "EuroSAT": ("eurosat/2750", ("2750","EuroSAT_RGB","EuroSAT/2750"), ("AnnualCrop","SeaLake")),
    "Flowers": ("flowers-102", ("flowers102","oxford_flowers"), ("jpg","imagelabels.mat","setid.mat")),
    "Food": ("food-101", ("food101",), ("images","meta/train.json","meta/test.json")),
    "OxfordPet": ("oxford-iiit-pet", ("oxford_pets","oxford-iiit-pets"), ("images","annotations/trainval.txt","annotations/test.txt")),
    "StanfordCars": ("stanford_cars", ("stanford-cars","cars"), ("cars_train","cars_test","devkit/cars_meta.mat","cars_test_annos_withlabels.mat")),
    "SUN397": ("SUN397", ("sun397","SUN397/SUN397"), ("ClassName.txt","a","y")),
}
# Digests recorded when these canonical archives were transferred to the research server.
ARCHIVES = {
    "DTD": ("dtd-r1.0.1.tar.gz", "e42855a52a4950a3b59612834602aa253914755c95b0cff9ead6d07395f8e205", "dtd"),
    "EuroSAT": ("EuroSAT_RGB.zip", "99ef0b96f0a6f92177ed3994e0b78548f6850243a1a8f8ca9ec8ee1320441ec3",""),
    "Flowers": ("102flowers.tgz","2d01ecc807db462958cfe3d92f57a8c252b4abd240eb955770201e45f783b246","flowers-102"),
    "Food": ("food-101.tar.gz","d97d15e438b7f4498f96086a4f7e2fa42a32f2712e87d3295441b2b6314053a4",""),
    "OxfordPet": ("pets-images.tar.gz","67195c5e1c01f1ab5f9b6a5d22b8c27a580d896ece458917e61d459337fa318d","oxford-iiit-pet"),
    "SUN397": ("SUN397.tar.gz","f404130965a7ad77bed5ececc71e720ab50f3cc1e1bb257257610d38f3b928ec",""),
}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verified_manifest(file, name):
    file = file.resolve(strict=True)
    manifest = json.loads(file.read_text(encoding="utf-8"))
    c, n, m = COUNT[name]
    if (manifest["name"] != name or len(manifest["classes"]) != c or len(manifest["prompts"]) != c
            or len(manifest["train"]) != n or len(manifest["test"]) != m):
        raise ValueError(f"Invalid {name} counts in {file}")
    if name in LAYOUTS and manifest["metadata"].get("author_commit") != "a17f9c24a4d31593a3792d0db447f5782cdc27e3":
        raise ValueError(f"Unrecognized {name} split provenance: {file}")
    arrays = manifest["metadata"].get("array_files", {})
    for rec in arrays.values():
        if sha(file.parent/rec["file"]) != rec["sha256"]:
            raise ValueError(f"Array differs: {rec['file']}")
    refs, ids, checked = set(), set(), set()
    for split in ("train", "test"):
        labels = set()
        for row in manifest[split]:
            key, identifier, label = row["path"], str(row["id"]), row["label"]
            sample = (key, row.get("index"))
            if identifier in ids or sample in refs or type(label) is not int or not 0 <= label < c:
                raise ValueError(f"Duplicate row or invalid class in {file}: {identifier}")
            ids.add(identifier)
            refs.add(sample)
            labels.add(label)
            if key not in checked:
                path = file.parent/key
                if not path.is_file():
                    raise FileNotFoundError(path)
                if "image_sha256" in row and sha(path) != row["image_sha256"]:
                    raise ValueError(f"Changed image: {path}")
                checked.add(key)
        if len(labels) != c:
            raise ValueError(f"Incomplete labels in {file} {split}")


def link(path, target):
    if path.is_symlink() or path.exists():
        if path.resolve(strict=True) != target.resolve(strict=True):
            raise ValueError(f"Existing link points to different data: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target.resolve(strict=True), target_is_directory=target.is_dir())


def search(roots, relatives, markers=()):
    for root in roots:
        for rel in relatives:
            p = root/rel
            if p.exists() and all((p/x).exists() for x in markers):
                return p
    return None


def prepare_array(name, stage, roots, allow_download):
    sys.path.insert(0, str(BASE/"MTIL"))
    import prepare_array_domains as arr
    sub = "cifar-100-python" if name == "CIFAR100" else "MNIST/raw"
    markers = ("train","test","meta") if name == "CIFAR100" else tuple(
        f"{s}-{kind}-idx{d}-ubyte" for s in ("train","t10k") for kind,d in (("images",3),("labels",1)))
    raw = search(roots, (sub, f"{name}/{sub}", "mnist/raw", "raw", ""), markers)
    if raw is None and name == "MNIST":
        packed = [search(roots, (f"{filename}.gz", f"MNIST/raw/{filename}.gz"))
                  for filename in markers]
        if all(packed):
            raw = stage/"raw"/sub
            raw.mkdir(parents=True, exist_ok=True)
            for filename, compressed in zip(markers, packed):
                with gzip.open(compressed,"rb") as src, (raw/filename).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    if raw is None and name == "CIFAR100":
        archive = search(roots, ("cifar-100-python.tar.gz",))
        if archive:
            from torchvision.datasets import CIFAR100
            from torchvision.datasets.utils import check_integrity, extract_archive
            if not check_integrity(str(archive), CIFAR100.tgz_md5):
                raise ValueError(f"Corrupt CIFAR-100 archive: {archive}")
            extract_archive(str(archive), str(stage/"raw"))
            raw = stage/"raw"/sub
    if raw is None:
        if not allow_download:
            raise FileNotFoundError(f"Missing {sub} or prepared {name}/domain.json")
        from torchvision import datasets
        target = stage/"raw"
        builder = datasets.CIFAR100 if name == "CIFAR100" else datasets.MNIST
        builder(str(target), train=True, download=True)
        builder(str(target), train=False, download=True)
        raw = target/sub
    ref = json.loads((BASE/"MTIL/prompts.json").read_text(encoding="utf-8"))
    arr.prepare(name, raw, stage, ref)
    return stage/name/"domain.json"


def prepare_caltech(stage, roots, source, allow_download):
    mod = load("caltech_preparation", BASE/"Caltech101/prepare_domain.py")
    mod.HERE = stage
    tree = search(roots, ("caltech101/101_ObjectCategories", "101_ObjectCategories",
                          "Caltech101/caltech101/101_ObjectCategories", ""), ("accordion","airplanes"))
    template = BASE/"Caltech101/domain.json"
    if tree and template.is_file():
        link(stage/"caltech101/101_ObjectCategories", tree)
        (stage/"domain.json").write_bytes(template.read_bytes())
    else:
        archive = search(roots, ("caltech-101.zip", "Caltech101/caltech-101.zip"))
        if archive is None:
            if not allow_download:
                raise FileNotFoundError("Missing Caltech101 archive or verified images and manifest")
            from torchvision.datasets.utils import download_url
            download_url(mod.OFFICIAL_URL, str(stage), "caltech-101.zip", md5=mod.ARCHIVE_MD5)
            archive = stage/"caltech-101.zip"
        mod.main(SimpleNamespace(archive=archive, source=source))
    return stage/"domain.json"


def unpack_registered(name, stage, roots, allow_download):
    if name not in ARCHIVES:
        return None
    from torchvision.datasets.utils import download_url, extract_archive, check_integrity
    fname, digest, relative = ARCHIVES[name]
    archive = search(roots, (fname, f"archives/{fname}", f"downloads/{fname}"))
    if not archive:
        return None
    store = stage/"extracted"
    target = store/relative
    target.mkdir(parents=True, exist_ok=True)
    mark = store/f".{digest}.extracted"
    if not mark.exists():
        if sha(archive) != digest:
            raise ValueError(f"Archive fingerprint differs: {archive}")
        extract_archive(str(archive), str(target))
        mark.touch()
    if name == "Flowers":
        from torchvision.datasets import Flowers102
        for field in ("label","setid"):
            f, md5 = Flowers102._file_dict[field]
            p = search(roots, (f, f"flowers-102/{f}"))
            if p:
                link(target/f, p)
            if not check_integrity(str(target/f), md5):
                if not allow_download:
                    raise FileNotFoundError(f"Missing flower annotation: {f}")
                download_url(Flowers102._download_url_prefix + f, str(target), f, md5)
    if name == "OxfordPet" and not (target/"annotations/test.txt").is_file():
        url = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz"
        md5 = "95a8c909bbe2e81eed6a22bccdf3f68f"
        p = search(roots, ("annotations.tar.gz", "pets-annotations.tar.gz","oxford-iiit-pet/annotations.tar.gz"))
        if not p and allow_download:
            download_url(url, str(target), "annotations.tar.gz", md5)
            p = target/"annotations.tar.gz"
        if not p or not check_integrity(str(p), md5):
            raise FileNotFoundError("Missing verified Oxford Pet annotations archive")
        extract_archive(str(p),str(target))
    return store


def prepare_registered(name, stage, roots, source, allow_download):
    sys.path.insert(0, str(BASE/"顺序一"))
    import prepare_next_data as original
    canonical, aliases, markers = LAYOUTS[name]
    def lookup(folders):
        names = (canonical, *aliases, name, "")
        tree = search(folders, names, markers)
        if tree:
            view = stage/"view"
            link(view/canonical, tree)
            return [view, *folders]
        return None
    locations = lookup(roots)
    if not locations:
        extracted = unpack_registered(name, stage, roots, allow_download)
        locations = lookup([extracted, *roots]) if extracted else None
    out = stage/"ready"
    original.run(SimpleNamespace(name=name, output=out, source=source, data_root=locations or roots,
                                 local_only=not allow_download, dry_run=False))
    return out/"domain.json"


def prepare(name, args):
    out = args.output_root/name
    out.mkdir(parents=True, exist_ok=True)
    dest = out/"domain.json"
    with (out/".prepare.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists():
            verified_manifest(dest, name)
            return dest
        roots = list(dict.fromkeys(q for p in args.data_root for q in
                     (p.resolve(),p.resolve()/"archives",p.resolve()/"downloads") if q.is_dir()))
        candidate = None
        for root in roots:
            existing = root/name/"domain.json"
            if existing.is_file():
                try:
                    verified_manifest(existing, name)
                except FileNotFoundError:
                    continue
                candidate = existing
                break
        if candidate is None:
            stage = out/".data"
            stage.mkdir(exist_ok=True)
            if name in ("CIFAR100","MNIST"):
                candidate = prepare_array(name, stage, roots, not args.local_only)
            elif name == "Caltech101":
                candidate = prepare_caltech(stage, roots, args.source, not args.local_only)
            else:
                candidate = prepare_registered(name, stage, roots, args.source, not args.local_only)
            verified_manifest(candidate, name)
        incoming = out/".manifest.pending"
        if incoming.is_symlink():
            incoming.unlink()
        link(incoming, candidate)
        os.replace(incoming, dest)
        return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", choices=ORDER, action="append", help="Repeat to select domains; default: all ten")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, action="append", default=[])
    parser.add_argument("--source", type=Path, required=True, help="Original MTIL directory with MTIL_datasets/collections.py")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    for domain in args.name or ORDER:
        print(f"{domain}: {prepare(domain, args)}", flush=True)
