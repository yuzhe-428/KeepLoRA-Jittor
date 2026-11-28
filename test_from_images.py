"""Independently test the saved Jittor checkpoint from all original held-out pixels and tokens."""
import argparse
import csv
import json
from pathlib import Path
import time

import jittor as jt
import numpy as np

from frozen_clip import FrozenCLIP, unit_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("jittor_results/checkpoint.npz"))
    parser.add_argument("--baseline", type=Path, default=Path("results/full_torch_logits.npy"))
    parser.add_argument("--output", type=Path, default=Path("results/end_to_end.json"))
    parser.add_argument("--predictions", type=Path, default=Path("results/test_predictions.csv"))
    args = parser.parse_args()
    with np.load(args.data / "inputs.npz") as test:
        images, labels, domains, ids = [test[k] for k in ("images_test", "y_test", "task_test", "tokens")]
    model = FrozenCLIP(args.data / "clip_weights.npz")
    with np.load(args.checkpoint) as saved:
        weight = jt.array(saved["weight"]).stop_grad()
    start = time.perf_counter()
    with jt.no_grad():
        text = unit_rows(model.encode_text(ids))
        scale = jt.exp(model.weight("logit_scale"))
        batches = []
        for i in range(0, len(images), 8):
            image = unit_rows(model.encode_image(jt.array(images[i:i+8]), merged_weight=weight))
            batches.append(((scale * image) @ text.transpose(0, 1)).numpy())
            print(f"Evaluated {min(i+8,len(images))}/{len(images)}", flush=True)
    elapsed = time.perf_counter() - start
    logits = np.concatenate(batches)
    oracle = np.load(args.baseline, allow_pickle=False)
    if logits.shape != oracle.shape:
        raise ValueError(f"Incorrect score shape: {logits.shape} vs {oracle.shape}")
    summary = {"n":len(images), "batch":8, "elapsed_seconds":elapsed, "domains":[],
               "logits_max_abs":float(np.abs(logits - oracle).max())}
    for d in (0, 1):
        mask = domains == d
        columns = slice(4*d, 4*d + 4)
        actual = logits[mask, columns].argmax(1)
        torch_pred = oracle[mask, columns].argmax(1)
        summary["domains"].append(dict(n=int(mask.sum()), correct=int((actual == labels[mask] - 4*d).sum()),
                                       agree=int((actual == torch_pred).sum())))
    summary["passed"] = summary["logits_max_abs"] <= .005 and all(x["agree"] == x["n"] for x in summary["domains"])
    samples = json.loads((args.data / "samples.json").read_text(encoding="utf8"))
    classes = samples["classes"]
    source_rows = samples["selected_dataset_row_ids_per_split"]["test"]
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    with args.predictions.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "test_row", "true_class", "torch_prediction",
                         "jittor_prediction", "correct", "max_abs_difference_8_scores"])
        for i, domain in enumerate(domains):
            base = int(domain) * 4
            cols = slice(base, base + 4)
            t = base + int(oracle[i, cols].argmax())
            j = base + int(logits[i, cols].argmax())
            writer.writerow([samples["domains"][domain], source_rows[i], classes[labels[i]],
                             classes[t], classes[j], int(j == labels[i]), float(np.abs(logits[i] - oracle[i]).max())])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

