"""Measure eight fixed batches through the last visual block and classifier."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
BATCH = 8
WARMUPS = 3
REPEATS = 7


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("framework", choices=("jittor", "torch", "combine"))
    args = parser.parse_args()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    if args.framework == "combine":
        records = {backend: json.loads((out / f"timings_{backend}.json").read_text())
                   for backend in ("jittor", "torch")}
        import numpy as np
        diff = np.abs(np.asarray(records["torch"].pop("last_logits"))
                      - np.asarray(records["jittor"].pop("last_logits")))
        if diff.max() > 5e-4:
            raise RuntimeError(f"Timed outputs differ by {diff.max()}")
        for key in ("samples", "batch_size", "input_sha256", "weight_sha256"):
            assert records["torch"][key] == records["jittor"][key], key
        result = {"scope": "Last visual out_proj, MLP, image projection and eight text scores",
                  "max_abs_logit_difference": float(diff.max()), **records}
        (out / "timings.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        for backend, entry in records.items():
            print(backend, entry["median_ms_per_64"], "ms / 64 images")
        return

    os.environ["nvcc_path"] = ""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "2"
    import numpy as np
    fixture = ROOT / "data" / "fixture.npz"
    checkpoint = ROOT / "torch_results" / "checkpoint.npz"
    with np.load(fixture, allow_pickle=False) as arrays:
        x = arrays["x_test"].copy()
        residual = arrays["res_test"].copy()
    with np.load(checkpoint, allow_pickle=False) as arrays:
        weight = arrays["weight"].copy()
    count = len(x)
    if count != 64 or x.dtype != np.float32 or weight.dtype != np.float32:
        raise ValueError("Expected 64 fixed FP32 test samples and FP32 merged weight")

    if args.framework == "torch":
        import torch
        from torch_baseline import Reference
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        model = Reference(fixture)
        make = torch.from_numpy
        context = torch.inference_mode
        version = torch.__version__
    else:
        import jittor as jt
        from jittor_model import VisualTail
        jt.flags.use_cuda = 0
        with np.load(fixture, allow_pickle=False) as arrays:
            model = VisualTail(arrays)
        def make(array):
            return jt.array(array).stop_grad()
        context = jt.no_grad
        version = jt.__version__

    weight_var = make(weight)
    batches = [(make(x[start:start+BATCH]), make(residual[start:start+BATCH]))
               for start in range(0, count, BATCH)]
    times = []
    output = np.empty((count, 8), dtype=np.float32)
    with context():
        for repeat in range(WARMUPS + REPEATS):
            start = perf_counter()
            for i, (attn, res) in enumerate(batches):
                # Reading all eight scores on CPU also synchronizes Jittor's lazy graph.
                output[i*BATCH:(i+1)*BATCH] = model.logits(attn, res, weight_var).numpy()
            elapsed = (perf_counter() - start) * 1000
            if repeat >= WARMUPS:
                times.append(elapsed)
    record = {
        "framework": args.framework, "version": version,
        "system": platform.platform(), "python": platform.python_version(), "device": "cpu",
        "threads": 2, "samples": count, "batch_size": BATCH, "warmup_passes": WARMUPS,
        "measured_passes": REPEATS, "batch_output_shape": [BATCH, 8],
        "all_pass_ms": times, "median_ms_per_64": float(np.median(times)),
        "input_sha256": hashlib.sha256(x.tobytes() + residual.tobytes()).hexdigest(),
        "weight_sha256": hashlib.sha256(weight.tobytes()).hexdigest(),
        "last_logits": output.tolist(),
    }
    (out / f"timings_{args.framework}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(args.framework, record["median_ms_per_64"], "ms / 64 images", flush=True)


if __name__ == "__main__":
    main()
