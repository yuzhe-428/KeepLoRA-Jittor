"""Measure how much of the gradient and the learned update lies in the protected space."""
import argparse
import json
from pathlib import Path

import jittor as jt
import numpy as np

from jittor_model import extend_basis, protected_pretrained_basis


def protected_energy(basis, matrix):
    """Fraction of squared Frobenius norm carried by protected input directions."""
    total = np.sum(matrix * matrix, dtype=np.float64)
    projected = basis.T @ matrix
    return float(np.sum(projected * projected, dtype=np.float64) / total) if total else 0.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture", type=Path, default=Path("data/jittor_fixture.npz"))
    p.add_argument("--evidence", type=Path, default=Path("jittor_results/evidence.npz"))
    p.add_argument("--out", type=Path, default=Path("results/protection.json"))
    args = p.parse_args()
    rows = []
    with np.load(args.fixture) as fixture, np.load(args.evidence) as evidence:
        previous = fixture["weight"]
        basis = protected_pretrained_basis(jt.array(previous).stop_grad())
        for task in (0, 1):
            name = f"task{task}_"
            u = basis.numpy().astype(np.float64)
            grad = evidence[name + "grad"].T.astype(np.float64)
            residual = evidence[name + "residual"].astype(np.float64)
            delta0 = evidence[name + "init_delta"]
            updated = evidence[name + "weight"]
            delta = (updated.astype(np.float64) - previous.astype(np.float64)).T
            rows.append({"domain": task, "protected_rank": int(u.shape[1]),
                         "raw_gradient_protected_energy_fraction": protected_energy(u, grad),
                         "residual_gradient_protected_energy_fraction": protected_energy(u, residual),
                         "merged_update_protected_energy_fraction": protected_energy(u, delta),
                         "merged_update_frobenius_norm": float(np.linalg.norm(delta)),
                         "initial_compensation_max_abs": float(np.abs((previous - delta0) + delta0 - previous).max())})
            previous = updated
            basis = extend_basis(basis, jt.array(fixture[f"mem{task}"]).stop_grad())
    report = json.dumps(rows, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
