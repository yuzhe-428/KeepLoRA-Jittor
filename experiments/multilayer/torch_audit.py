"""Trace three final visual-key subspace thresholds using saved per-task KeepLoRA factors."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch_reference import Engine, KeepLoRA, ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=ROOT / "data/raw/ViT-B-16.pt")
    p.add_argument("--inputs", type=Path, default=ROOT / "data/multilayer/inputs.npz")
    p.add_argument("--out", type=Path, default=ROOT / "results/multilayer/torch_stable")
    p.add_argument("--keys", nargs="+", default=["vis.7.k", "vis.9.k", "vis.10.k"])
    p.set_defaults(first=0, batch=4, rank=16)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = Engine(args)
    factors = np.load(args.out / "adapters.npz", allow_pickle=False)
    bases = {}
    rows = []
    matrices = {}
    for key in args.keys:
        width = model.projs[key].weight.shape[0]
        u, s, _ = torch.linalg.svd(model.projs[key].weight)
        n = max(1, int(torch.sum(torch.cumsum(s ** 2 / torch.sum(s ** 2), 0) < .85)))
        bases[key] = u[:, :n].contiguous()
        model.projs[key].adapter = KeepLoRA(width, width, args.rank, 1, dtype=torch.float32)
    for task in range(2):
        for key, mod in model.projs.items():
            a = torch.from_numpy(factors[f"t{task}.{key}.a"])
            b0 = torch.from_numpy(factors[f"t{task}.{key}.b0"])
            db = torch.from_numpy(factors[f"t{task}.{key}.db"])
            mod.weight.sub_(((a @ b0)/args.rank).T)
            mod.weight.add_(((a @ (b0+db))/args.rank).T)
        for key in args.keys:
            mod = model.projs[key]
            mod.collect = True
            mod.adapter.accumulated_feature_matrix = None
            mod.adapter.num_accumulated_samples.zero_()
        for ix in torch.nonzero(model.d["task_train"] == task).flatten().split(args.batch):
            model.embed("vis", model.initial_input["train"][:, ix])
        for key in args.keys:
            mod = model.projs[key]
            mod.collect = False
            x = mod.adapter.accumulated_feature_matrix
            basis = bases[key]
            matrices[f"task{task}.{key}.features"] = x.numpy().copy()
            matrices[f"task{task}.{key}.basis_before"] = basis.numpy().copy()
            residual = x - (basis @ basis.T) @ x
            u, s, _ = torch.linalg.svd(residual, full_matrices=False)
            raw = torch.linalg.svdvals(x)
            energy = (s*s).sum()
            total = (raw*raw).sum()
            frac = (total-energy)/total
            n = 0
            lo = float(frac)
            while n < len(s) and frac < .99:
                lo = float(frac)
                frac = frac + s[n]*s[n]/total
                n += 1
            rows.append({"task": task, "key": key, "rank_before": basis.shape[1],
                         "rank_after": min(basis.shape[0], basis.shape[1]+n),
                         "original_svd_energy": float(total), "float64_energy": float((x.double()**2).sum()),
                         "frac_at_rank_minus_one": lo, "frac_at_rank": float(frac)})
            bases[key] = torch.cat((basis, u[:, :n]), dim=1)[:, :basis.shape[0]].contiguous()
    (args.out / "subspace_thresholds.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    np.savez_compressed(args.out / "space_audit.npz", **matrices)
    print(json.dumps(rows))


if __name__ == "__main__":
    with torch.no_grad():
        main()

