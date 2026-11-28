"""Compare independent adapter factors and realized low-rank updates without dense materialization."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def dot_product(a, b, c, d):
    return float(np.sum((a.T @ c) * (b @ d.T)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=ROOT / "results/multilayer_full")
    p.add_argument("--torch-dir", default="torch")
    p.add_argument("--jittor-dir", default="jittor")
    p.add_argument("--task", type=int, choices=[0,1], default=0)
    args = p.parse_args()
    t = args.task
    tx = args.runs / args.torch_dir
    jx = args.runs / args.jittor_dir
    left = tx / f"task{t}_factors.npz"
    right = jx / f"task{t}_factors.npz"
    if not left.exists():
        left = tx / "adapters.npz"
    if not right.exists():
        right = jx / "factors.npz"
    values = {}
    with np.load(left) as x, np.load(right) as y:
        for tower in ("vis", "txt"):
            for layer in range(12):
                for op in "qkvo":
                    key = f"{tower}.{layer}.{op}"
                    tp, jp = f"t{t}.{key}", f"task{t}_{key}"
                    a = x[tp+".a"].astype(np.float64)
                    b = x[tp+".db"].astype(np.float64)
                    c = y[jp+".A"].astype(np.float64)
                    d = y[jp+".B1"].astype(np.float64)-y[jp+".B0"].astype(np.float64)
                    rank = a.shape[1]
                    dots = np.abs((a*c).sum(0))
                    same_plane = np.linalg.svd(a.T @ c, compute_uv=False)
                    left_sq = dot_product(a,b,a,b)
                    right_sq = dot_product(c,d,c,d)
                    cross = dot_product(a,b,c,d)
                    diff = max(0., left_sq + right_sq - 2*cross) ** .5
                    values[key] = {"min_absolute_matching_column_dot": float(dots.min()),
                        "min_principal_cosine": float(same_plane[-1]), "update_norm_torch": left_sq**.5/rank,
                        "update_diff": diff/rank, "relative_update_diff": diff / max(left_sq**.5, 1e-300)}
    report = {"task": t, "torch": args.torch_dir, "jittor": args.jittor_dir, "per_projection": values}
    dest = args.runs / f"factors_{args.torch_dir}_{args.jittor_dir}_task{t}.json"
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("largest update differences", sorted(((rel["update_diff"], k, rel["relative_update_diff"])
          for k, rel in values.items()), reverse=True)[:5])
    print("lowest principal cosines", sorted(((rel["min_principal_cosine"], k)
          for k, rel in values.items()))[:5])


if __name__ == "__main__":
    main()

