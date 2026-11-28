"""Check native Jittor image/text encoders against full-length PyTorch CLIP inference."""

import argparse
import json
from pathlib import Path
import time

import jittor as jt
import numpy as np

from frozen_clip import FrozenCLIP, unit_rows


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--weights", type=Path, default=Path("data/clip_weights.npz"))
    args.add_argument("--inputs", type=Path, default=Path("data/inputs.npz"))
    args.add_argument("--fixture", type=Path, default=Path("data/fixture.npz"))
    args.add_argument("--per-domain", type=int, default=2)
    args.add_argument("--output", type=Path, default=Path("results/encoders.json"))
    opts = args.parse_args()
    if opts.per_domain < 1:
        args.error("--per-domain must be positive")
    inputs = np.load(opts.inputs)
    fixture = np.load(opts.fixture)
    ids = np.concatenate([np.flatnonzero(inputs["task_test"] == t)[:opts.per_domain]
                          for t in np.unique(inputs["task_test"])])
    print(f"Checking independent encoders on held-out images {ids.tolist()}", flush=True)
    model = FrozenCLIP(opts.weights)
    start = time.perf_counter()
    with jt.no_grad():
        text = unit_rows(model.encode_text(inputs["tokens"])).numpy()
        print(f"Encoded {len(text)} class prompts", flush=True)
        images = []
        for i in ids:
            batch = jt.array(inputs["images_test"][i:i + 1])
            images.append(unit_rows(model.encode_image(batch)).numpy())
            print(f"Encoded held-out image {int(i)}", flush=True)
    images = np.concatenate(images)
    ref_im = inputs["reference_image_features_test"][ids]
    ref_text = fixture["text_features"]
    comparisons = {
        "image_embedding_max_abs": float(np.abs(images - ref_im).max()),
        "text_embedding_max_abs": float(np.abs(text - ref_text).max()),
        "cosine_matrix_max_abs": float(np.abs(images @ text.T - ref_im @ ref_text.T).max()),
    }
    report = dict(test_indices=ids.tolist(), class_prompts=len(text), elapsed_seconds=time.perf_counter() - start,
                  tolerance_max_abs=0.002, **comparisons)
    report["passed"] = all(value < report["tolerance_max_abs"] for value in comparisons.values())
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    opts.output.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2), flush=True)
    if not report["passed"]:
        raise SystemExit("Frozen CLIP numerical agreement check failed.")


if __name__ == "__main__":
    main()
