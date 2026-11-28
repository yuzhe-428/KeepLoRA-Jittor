"""Build the dual-encoder benchmark from the expanded raw image and token manifest."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prepare_data import normalized_images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-classes", action="store_true")
    parser.add_argument("--train-per-class", type=int, default=2)
    parser.add_argument("--test-per-class", type=int, default=4)
    args = parser.parse_args()
    source = ROOT / "data/expanded/raw.npz"
    expanded = json.loads((ROOT / "results/expanded/samples.json").read_text(encoding="utf-8"))
    classes = list(range(110)) if args.all_classes else [0, 1, 2, 3, 100, 101, 102, 103]
    experiment = "multilayer_full" if args.all_classes else "multilayer"
    out = ROOT / "data" / experiment
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"source_manifest": "results/expanded/samples.json", "source_indices": classes,
                "names": [expanded["classes"][c] for c in classes], "splits": {}}
    arrays = {}
    with np.load(source, allow_pickle=False) as raw:
        arrays["tokens"] = raw["tokens"][classes]
        arrays["class_counts"] = np.array([sum(c < 100 for c in classes), sum(c >= 100 for c in classes)])
        for split, k in (("train", args.train_per_class), ("test", args.test_per_class)):
            rows = expanded["splits"][split]
            labels = np.asarray(rows["label"])
            ids = np.sort(np.concatenate([np.flatnonzero(labels == c)[:k] for c in classes]))
            if len(ids) != k * len(classes):
                raise ValueError(f"Missing classes: {split}")
            task = np.asarray(rows["domain"])[ids]
            imgs = []
            for t in (0, 1):
                offset = rows["domain"].index(t)
                imgs.append(normalized_images(raw[f"{split}_d{t}"][ids[task == t] - offset]))
            arrays[split + "_images"] = np.concatenate(imgs)
            arrays["task_" + split] = task
            arrays["y_" + split] = np.asarray([classes.index(int(v)) for v in labels[ids]])
            manifest["splits"][split] = {"expanded_positions": ids.tolist(),
                "source_row": np.asarray(rows["row"])[ids].tolist(), "labels": arrays["y_" + split].tolist(),
                "domain": task.tolist()}
    path = out / "inputs.npz"
    np.savez_compressed(path, **arrays)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    manifest["inputs_sha256"] = digest.hexdigest()
    manifest_path = ROOT / "results" / experiment / "samples.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(path, manifest["inputs_sha256"])


if __name__ == "__main__":
    main()

