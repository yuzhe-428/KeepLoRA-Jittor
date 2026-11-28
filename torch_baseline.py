"""Train/test the PyTorch v1 reference on cached last-block CLIP activations."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from prepare_data import source_module


class Reference:
    def __init__(self, fixture):
        with np.load(fixture, allow_pickle=False) as arrays:
            self.d = {k: torch.from_numpy(arrays[k]) for k in arrays.files}

    def logits(self, x, residual, weight, adapter=None):
        d = self.d
        y = F.linear(x, weight, d["bias"])
        if adapter is not None:
            y = y + adapter(x)
        y = residual + y
        h = F.layer_norm(y, (y.shape[-1],), d["ln2_w"], d["ln2_b"])
        h = F.linear(h, d["fc_w"], d["fc_b"])
        h = h * torch.sigmoid(1.702 * h)
        y = y + F.linear(h, d["proj_w"], d["proj_b"])
        y = F.layer_norm(y, (y.shape[-1],), d["lnpost_w"], d["lnpost_b"])
        return (d["logit_scale"] * F.normalize(y @ d["visual_proj"], dim=-1)) @ d["text_features"].T

    @torch.no_grad()
    def evaluate(self, weight):
        d = self.d
        logits = self.logits(d["x_test"], d["res_test"], weight)
        rows = []
        for task in (0, 1):
            mask = d["task_test"] == task
            scores = logits[mask, 4 * task:4 * task + 4]
            labels = d["y_test"][mask] - 4 * task
            right = int((scores.argmax(dim=1) == labels).sum().item())
            rows.append({"correct": right, "n": len(labels), "accuracy": right / len(labels),
                         "loss": float(F.cross_entropy(scores, labels))})
        return logits, rows

    def grad_estimate(self, weight, batches, task):
        independent = weight.detach().clone().requires_grad_(True)
        grads = []
        for ix in batches:
            loss = self.train_loss(ix, task, independent)
            grads.append(torch.autograd.grad(loss, independent)[0])
        return sum(grads) / len(batches)

    def train_loss(self, ix, task, weight, adapter=None):
        d = self.d
        scores = self.logits(d["x_train"][ix], d["res_train"][ix], weight, adapter)
        return F.cross_entropy(scores[:, 4 * task:4 * task + 4], d["y_train"][ix] - 4 * task)


def asarray(tensor):
    return tensor.detach().cpu().numpy()


def run_train(ref, args):
    t0 = time.perf_counter()
    log_lines = []
    def log(msg):
        log_lines.append(msg)
        print(msg, flush=True)
    model_dir = args.mtil / "model"
    # Run the original low-rank module and the original subspace update.
    keep_type = source_module(model_dir / "peft_modules.py", "official_peft_modules").KeepLoRA
    basis_type = source_module(model_dir / "prin_subspace.py", "official_subspace").PrinSubspace
    feature_store = basis_type(["vit_o"], log)
    weight = ref.d["weight"].clone()
    feature_store.update_prin_subspace({"vit_o": [weight]}, {"vit_o": 0.85})
    result = {"torch": torch.__version__, "device": "cpu", "rank": args.rank,
              "batch": args.batch, "epochs_per_domain": args.epochs, "steps": [], "stage_evaluations": []}
    logits, row = ref.evaluate(weight)
    evidence = {"initial_logits": asarray(logits)}
    result["stage_evaluations"].append(row)
    log(f"Initial per-domain test: {row}")
    for task in (0, 1):
        task_start = time.perf_counter()
        prefix = f"task{task}_"
        rows = torch.nonzero(ref.d["task_train"] == task).flatten()
        batches = rows.split(args.batch)
        grad = ref.grad_estimate(weight, batches, task)
        protected = feature_store.prin_subspace_dict["vit_o"][0]
        residual = grad.T - (protected @ protected.T) @ grad.T
        torch.manual_seed(42 + task)
        # Identical q=4*r and power iterations as v1 Trainer.out_proj_weight_process.
        u, s, v = torch.svd_lowrank(residual, q=4 * args.rank, niter=4)
        a = u[:, :args.rank].contiguous()
        b = (v.T[:args.rank] * s[:args.rank, None]).contiguous()
        # Fix the arbitrary SVD signs to compare factor gradients across backends.
        signs = a[a.abs().argmax(dim=0), torch.arange(args.rank)].sign()
        a = a * signs
        b = b * signs[:, None]
        adapter = keep_type(weight.shape[1], weight.shape[0], r=args.rank, lora_alpha=1,
                            use_rslora=False, dtype=torch.float32)
        with torch.no_grad():
            adapter.lora_A.copy_(a)
            adapter.lora_B.copy_(b)
            adjusted_weight = weight - adapter.get_delta_weight()
        optim = torch.optim.AdamW([adapter.lora_B], lr=args.lr, weight_decay=.01)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optim, max_lr=args.lr,
                                                        epochs=args.epochs, steps_per_epoch=len(batches))
        evidence[prefix + "grad"] = asarray(grad)
        evidence[prefix + "residual"] = asarray(residual)
        evidence[prefix + "rank_before"] = np.int64(protected.shape[1])
        evidence[prefix + "init_delta"] = asarray(adapter.get_delta_weight())
        losses = []
        for epoch in range(args.epochs):
            for batch_index, ix in enumerate(batches):
                loss = ref.train_loss(ix, task, adjusted_weight, adapter)
                optim.zero_grad()
                loss.backward()
                if not losses:
                    evidence[prefix + "first_db"] = asarray(adapter.lora_B.grad).copy()
                lr = optim.param_groups[0]["lr"]
                beta1 = optim.param_groups[0]["betas"][0]
                losses.append(loss.item())
                result["steps"].append({"domain": task, "epoch": epoch + 1, "batch": batch_index + 1,
                                        "loss": losses[-1], "lr": lr, "beta1": beta1})
                optim.step()
                scheduler.step()
            log(f"Domain {task} epoch {epoch + 1}: mean loss {np.mean(losses[-len(batches):]):.8f}")
        with torch.no_grad():
            weight = adjusted_weight + adapter.get_delta_weight()
        _, test_result = ref.evaluate(weight)
        evidence[prefix + "losses"] = np.array(losses)
        evidence[prefix + "weight"] = asarray(weight)
        logits, _ = ref.evaluate(weight)
        evidence[prefix + "logits"] = asarray(logits)
        result["stage_evaluations"].append(test_result)
        feature_store.update_prin_subspace({"vit_o": [ref.d[f"mem{task}"]]}, {"vit_o": 0.99})
        evidence[prefix + "rank_after"] = np.int64(feature_store.prin_subspace_dict["vit_o"][0].shape[1])
        log(f"Domain {task}: protected {protected.shape[1]} -> "
            f"{evidence[prefix + 'rank_after']}; elapsed {time.perf_counter() - task_start:.2f}s; test={test_result}")
    result["elapsed_seconds"] = time.perf_counter() - t0
    np.savez_compressed(args.out / "checkpoint.npz", weight=asarray(weight))
    np.savez_compressed(args.out / "evidence.npz", **evidence)
    (args.out / "logs.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.out / "train.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    project = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "test"))
    p.add_argument("--fixture", type=Path, default=project / "data" / "fixture.npz")
    p.add_argument("--out", type=Path, default=project / "torch_results")
    p.add_argument("--mtil", type=Path, default=project / "upstream" / "MTIL",
                   help="KeepLoRA v1 source directory (bundled by default)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    ref = Reference(args.fixture)
    if args.mode == "train":
        run_train(ref, args)
    else:
        with np.load(args.out / "checkpoint.npz", allow_pickle=False) as cp:
            logits, rows = ref.evaluate(torch.from_numpy(cp["weight"]))
        (args.out / "test.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(json.dumps(rows))
