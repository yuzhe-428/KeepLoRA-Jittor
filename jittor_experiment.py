"""Train or independently reload and evaluate the two-domain KeepLoRA model in Jittor."""
import argparse
import json
import time
from pathlib import Path

import jittor as jt
from jittor import nn
import numpy as np

from jittor_model import AdamW, KeepAdapter, VisualTail, extend_basis, one_cycle, protected_pretrained_basis


class Experiment:
    def __init__(self, fixture):
        with np.load(fixture, allow_pickle=False) as data:
            self.model = VisualTail(data)
            self.weight = jt.array(data["weight"]).stop_grad()
            self.domains = {split: data["task_" + split] for split in ("train", "test")}
            self.labels = {split: data["y_" + split].astype(np.int32) for split in ("train", "test")}
            self.x = {split: jt.array(data["x_" + split]).stop_grad() for split in ("train", "test")}
            self.res = {split: jt.array(data["res_" + split]).stop_grad() for split in ("train", "test")}
            self.mem = [jt.array(data["mem" + str(domain)]).stop_grad() for domain in (0, 1)]

    def train_loss(self, rows, domain, weight, adapter=None):
        ix = jt.array(rows.astype(np.int32))
        scores = self.model.logits(self.x["train"][ix], self.res["train"][ix], weight, adapter)
        labels = jt.array(self.labels["train"][rows] - 4 * domain).int32()
        return nn.cross_entropy_loss(scores[:, 4 * domain:4 * (domain + 1)], labels)

    def gradient_estimate(self, weight, batches, domain):
        calibration_weight = weight.clone().detach().start_grad()
        grads = []
        for rows in batches:
            loss = self.train_loss(rows, domain, calibration_weight)
            grad = jt.grad(loss, calibration_weight).detach().stop_grad()
            grads.append(grad)
        return (sum(grads) / len(grads)).detach().stop_grad()

    def evaluate(self, weight):
        with jt.no_grad():
            scores = self.model.logits(self.x["test"], self.res["test"], weight)
            scores_np = scores.numpy()
            rows = []
            for domain in (0, 1):
                mask = self.domains["test"] == domain
                logits = scores_np[mask, 4 * domain:4 * (domain + 1)]
                labels = self.labels["test"][mask] - 4 * domain
                hit = int(np.sum(logits.argmax(axis=1) == labels))
                loss = nn.cross_entropy_loss(jt.array(logits), jt.array(labels)).item()
                rows.append({"correct": hit, "n": int(mask.sum()), "accuracy": hit / int(mask.sum()),
                             "loss": float(loss)})
        return scores_np, rows


def save_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def train(exp, args):
    start = time.perf_counter()
    lines = []
    def log(message):
        print(message, flush=True)
        lines.append(message)
        (args.out / "train.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

    weight = exp.weight
    protected = protected_pretrained_basis(weight)
    logits, initial_rows = exp.evaluate(weight)
    evidence = {"initial_logits": logits}
    record = {"jittor": jt.__version__, "device": "cuda" if jt.flags.use_cuda else "cpu",
              "rank": args.rank, "batch": args.batch, "epochs_per_domain": args.epochs,
              "steps": [], "stage_evaluations": [initial_rows]}
    log(f"Initial test: {initial_rows}; pretrained protected rank {protected.shape[1]}")
    for domain in (0, 1):
        task_start = time.perf_counter()
        rows = np.flatnonzero(exp.domains["train"] == domain)
        batches = [rows[i:i + args.batch] for i in range(0, len(rows), args.batch)]
        total_steps = args.epochs * len(batches)
        prefix = f"task{domain}_"
        grad = exp.gradient_estimate(weight, batches, domain)
        adapter = KeepAdapter(grad, protected, args.rank)
        initial_delta = adapter.delta().detach().stop_grad()
        adjusted_weight = (weight - initial_delta).detach().stop_grad()
        optimizer = AdamW(adapter.b)
        evidence[prefix + "grad"] = grad.numpy()
        evidence[prefix + "residual"] = adapter.residual.numpy()
        evidence[prefix + "init_delta"] = initial_delta.numpy()
        evidence[prefix + "rank_before"] = np.int64(protected.shape[1])
        losses = []
        for epoch in range(args.epochs):
            for batch, indices in enumerate(batches):
                loss = exp.train_loss(indices, domain, adjusted_weight, adapter)
                db = jt.grad(loss, adapter.b).detach().stop_grad()
                lr, beta1 = one_cycle(len(losses), total_steps, args.lr)
                loss_value = float(loss.item())
                if not losses:
                    evidence[prefix + "first_db"] = db.numpy()
                losses.append(loss_value)
                adapter.b = optimizer.step(adapter.b, db, lr, beta1)
                record["steps"].append({"domain": domain, "epoch": epoch + 1, "batch": batch + 1,
                                        "loss": loss_value, "lr": lr, "beta1": beta1})
            log(f"Domain {domain} epoch {epoch + 1}: mean loss {np.mean(losses[-len(batches):]):.8f}")
        weight = (adjusted_weight + adapter.delta()).detach().stop_grad()
        logits, rows = exp.evaluate(weight)
        evidence[prefix + "weight"] = weight.numpy()
        evidence[prefix + "logits"] = logits
        evidence[prefix + "losses"] = np.asarray(losses)
        record["stage_evaluations"].append(rows)
        protected = extend_basis(protected, exp.mem[domain])
        evidence[prefix + "rank_after"] = np.int64(protected.shape[1])
        elapsed = time.perf_counter() - task_start
        record.setdefault("domain_seconds", []).append(elapsed)
        log(f"Domain {domain}: protected {int(evidence[prefix+'rank_before'])} -> {protected.shape[1]}; "
            f"elapsed {elapsed:.2f}s; test={rows}")
    record["elapsed_seconds"] = time.perf_counter() - start
    status_file = Path("/proc/self/status")
    if status_file.is_file():
        for line in status_file.read_text().splitlines():
            if line.startswith("VmHWM:"):
                record["peak_resident_memory_kib"] = int(line.split()[1])
                break
    np.savez_compressed(args.out / "checkpoint.npz", weight=weight.numpy())
    np.savez_compressed(args.out / "evidence.npz", **evidence)
    save_json(args.out / "logs.json", record)


def main():
    project = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "test"))
    p.add_argument("--fixture", default=project / "data" / "jittor_fixture.npz", type=Path)
    p.add_argument("--out", default=project / "jittor_results", type=Path)
    p.add_argument("--epochs", default=4, type=int)
    p.add_argument("--batch", default=8, type=int)
    p.add_argument("--rank", default=16, type=int)
    p.add_argument("--lr", default=1e-3, type=float)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    exp = Experiment(args.fixture)
    if args.mode == "train":
        train(exp, args)
    else:
        started = time.perf_counter()
        with np.load(args.out / "checkpoint.npz", allow_pickle=False) as checkpoint:
            _, rows = exp.evaluate(jt.array(checkpoint["weight"]).stop_grad())
        save_json(args.out / "test.json", rows)
        print(json.dumps({"domains": rows, "elapsed_seconds": time.perf_counter() - started}), flush=True)


if __name__ == "__main__":
    main()
