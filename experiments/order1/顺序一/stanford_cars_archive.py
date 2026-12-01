"""Acquire the previously verified Stanford Cars mirror when training reaches its domain."""
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile
import zlib


URL = "https://www.kaggle.com/api/v1/datasets/download/rickyyyyyyy/torchvision-stanford-cars"
SIZE = 1959684336
SHA256 = "8029e3f9a9d16ec3cce08e6147cf38eaf6c8209f8d8f86b5a2f2e798b1f34424"
NAME = "stanford-cars.zip"
MAT_FILES = {"devkit/cars_meta.mat", "devkit/cars_train_annos.mat", "cars_test_annos_withlabels.mat"}
IMAGE_MEMBER = re.compile(r"cars_(?:train|test)/[0-9]{5}\.jpg")


def check_archive(path, expected_size, expected_sha):
    if path.stat().st_size != expected_size:
        raise ValueError(f"{path}: expected {expected_size} bytes, found {path.stat().st_size}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    if h.hexdigest() != expected_sha:
        raise ValueError(f"{path}: SHA-256 {h.hexdigest()}, expected {expected_sha}")


def read_response(response, partial, offset, size):
    kind = response.headers.get("Content-Type", "").split(";")[0].lower()
    path = urlsplit(response.geturl()).path.lower()
    if kind.startswith("text/") or kind in ("application/json", "application/xml") or any(
        p in path for p in ("/account/login", "/signin", "/login")):
        raise RuntimeError(f"StanfordCars: mirror returned a webpage or account prompt (HTTP {response.status}, {kind})")
    if response.status == 206:
        matched = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if not matched:
            raise ValueError("StanfordCars: missing response byte range")
        first, last, total = map(int, matched.groups())
        if first != offset or total != size or last < first or last >= size:
            raise ValueError("StanfordCars: mirror returned a different byte range or archive size")
        expected_body = last - first + 1
    elif response.status == 200:
        expected_body = size
        if offset:
            # Servers that ignore Range can still resume after proving every consumed prefix byte.
            with partial.open("rb") as previous:
                for chunk in iter(lambda: previous.read(1024 * 1024), b""):
                    if response.read(len(chunk)) != chunk:
                        raise ValueError("StanfordCars: existing prefix differs from the server")
    else:
        raise RuntimeError(f"StanfordCars: HTTP {response.status}")
    length = response.headers.get("Content-Length")
    if length is not None and int(length) != expected_body:
        raise ValueError("StanfordCars: response length differs from the requested archive")
    remaining = expected_body if response.status == 206 else size - offset
    with partial.open("ab") as dst:
        if not offset:
            header = response.read(4)
            if header != b"PK\x03\x04":
                raise ValueError("StanfordCars: response is not a ZIP archive")
            dst.write(header)
            remaining -= 4
        while remaining:
            data = response.read(min(1024 * 1024, remaining))
            if not data:
                raise ConnectionError("StanfordCars: interrupted transfer")
            dst.write(data)
            remaining -= len(data)
        if response.read(1):
            raise ValueError("StanfordCars: response exceeds the declared length")


def fetch(dest, url=URL, expected_size=SIZE, expected_sha=SHA256):
    partial = dest.with_suffix(".zip.part")
    for p in (dest, partial):
        if p.is_symlink():
            raise ValueError(f"Unexpected link: {p}")
    if dest.exists():
        check_archive(dest, expected_size, expected_sha)
        return dest
    failures = 0
    while True:
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > expected_size:
            raise ValueError("StanfordCars: partial archive exceeds the registered size")
        if offset == expected_size:
            break
        req = Request(url, headers={"Range":f"bytes={offset}-", "Accept":"application/zip, application/octet-stream"})
        try:
            with urlopen(req, timeout=90) as response:
                read_response(response, partial, offset, expected_size)
            failures = 0
        except HTTPError as err:
            if err.code in (401, 403):
                raise RuntimeError(f"StanfordCars: mirror refused anonymous access (HTTP {err.code} {err.reason}). Supply an authorized dataset via --data-root.") from None
            failures += 1
            if err.code not in (408, 429, 500, 502, 503, 504) or failures >= 4:
                raise RuntimeError(f"StanfordCars: HTTP {err.code} {err.reason}") from None
            delay = err.headers.get("Retry-After", "")
            if delay.isdigit() and int(delay) > 120:
                raise RuntimeError(f"StanfordCars: HTTP {err.code}; retry after {delay} seconds.") from None
            time.sleep(int(delay) if delay.isdigit() else 2 ** (failures-1))
        except (URLError, TimeoutError, ConnectionError, http.client.IncompleteRead) as err:
            failures += 1
            if failures >= 4:
                raise RuntimeError(f"StanfordCars: transfer interrupted ({type(err).__name__}); retained {partial}") from err
            time.sleep(2 ** (failures-1))
    check_archive(partial, expected_size, expected_sha)
    os.replace(partial, dest)
    return dest


def safe_name(info):
    name = info.filename.rstrip("/")
    parts = name.split("/")
    mode = stat.S_IFMT(info.external_attr >> 16)
    windows = PureWindowsPath(name)
    if (not name or windows.is_absolute() or windows.drive or "\\" in name or
        any(p in ("", ".", "..") or PureWindowsPath(p).is_reserved() or p.endswith((" ", ".")) or
            re.search(r'[<>:"|?*\x00-\x1f]', p) for p in parts) or
        mode not in (0, stat.S_IFDIR, stat.S_IFREG) or (info.external_attr & 0x400)):
        raise ValueError(f"Unsafe StanfordCars ZIP member: {info.filename!r}")
    return PurePosixPath(*parts)


def existing_matches(path, info):
    if not path.is_file() or path.stat().st_size != info.file_size:
        return False
    crc = 0
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            crc = zlib.crc32(block, crc)
    return crc == info.CRC


def unpack(path, root, split_counts=(8144, 8041)):
    root = root.resolve()
    folder = root / "stanford_cars"
    with ZipFile(path) as z:
        members = [(safe_name(i), i) for i in z.infolist()]
        roots = [n.parents[1] for n, i in members if not i.is_dir() and n.parts[-2:] == ("devkit","cars_meta.mat")]
        if len(roots) != 1:
            raise ValueError("StanfordCars: expected a unique devkit/cars_meta.mat")
        selected = {}
        for n, i in members:
            if i.is_dir() or not n.is_relative_to(roots[0]):
                continue
            rel = n.relative_to(roots[0]).as_posix()
            if rel in MAT_FILES or IMAGE_MEMBER.fullmatch(rel):
                if rel in selected:
                    raise ValueError(f"StanfordCars: duplicate member {rel}")
                selected[rel] = i
        counts = tuple(sum(n.startswith("cars_"+split+"/") for n in selected) for split in ("train","test"))
        if counts != split_counts or not MAT_FILES.issubset(selected):
            raise ValueError(f"StanfordCars: expected {split_counts} images and three annotation files, found {counts}")
        for rel, i in selected.items():
            target = folder.joinpath(*PurePosixPath(rel).parts)
            temp = target.with_suffix(target.suffix + ".unpacking")
            if (target.resolve() != target or temp.resolve() != temp or not target.is_relative_to(root)):
                raise ValueError(f"Unexpected filesystem link in extraction path: {rel}")
            if existing_matches(target, i):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(i) as src, temp.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024*1024)
            os.replace(temp, target)


@contextmanager
def acquisition_lock(root):
    lock = root / "acquisition.lock"
    if lock.resolve() != lock:
        raise ValueError(f"Unexpected acquisition lock link: {lock}")
    f = lock.open("a+b")
    try:
        if not f.tell():
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        f.close()


def prepare(raw, other_roots, download=True):
    managed = raw.resolve() / "registered-mirror"
    if managed.resolve() != managed:
        raise ValueError(f"Unexpected StanfordCars staging link: {managed}")
    managed.mkdir(parents=True, exist_ok=True)
    with acquisition_lock(managed):
        candidates = [d / NAME for d in other_roots] + [raw / NAME, managed / NAME]
        archived = next((p for p in candidates if p.is_file()), None)
        if archived is not None:
            check_archive(archived, SIZE, SHA256)
        elif download:
            archived = fetch(managed / NAME)
        else:
            raise FileNotFoundError("StanfordCars: no local verified archive or complete TorchVision tree.")
        unpack(archived, managed)
        record = managed / "registered_archive.json"
        temp = managed / "registered_archive.json.tmp"
        if record.resolve() != record or temp.resolve() != temp:
            raise ValueError("Unexpected StanfordCars archive record link")
        temp.write_text(json.dumps({"url":URL,"bytes":SIZE,"sha256":SHA256},indent=2),encoding="utf8")
        os.replace(temp, record)
    return managed
