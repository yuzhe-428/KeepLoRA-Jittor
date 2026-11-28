"""Train or evaluate KeepLoRA adapters in both CLIP towers on the matched domain sequence."""
import argparse
import gc
import json
import sys
import time
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prepare_data import source_module
from stable_factors import stable_factors

UP = ROOT / "upstream/MTIL"
KeepLoRA = source_module(UP / "model/peft_modules.py", "keep_modules_multi").KeepLoRA
PrinSubspace = source_module(UP / "model/prin_subspace.py", "keep_subspaces_multi").PrinSubspace
model_api = source_module(UP / "clip/model.py", "clip_multi")


def exact_svd(matrix):
    try:
        return torch.linalg.svd(matrix, full_matrices=False)
    except torch.linalg.LinAlgError:
        if not torch.isfinite(matrix).all():
            raise
        from scipy.linalg import svd
        factors = svd(matrix.detach().numpy(), full_matrices=False, check_finite=True, lapack_driver="gesvd")
        print("Used QR-based GESVD on a finite matrix", tuple(matrix.shape), flush=True)
        return tuple(torch.from_numpy(f.copy()) for f in factors)


def exact_layer_norm(module, x):
    mean = x.mean(-1, keepdim=True)
    variance = ((x*x).mean(-1, keepdim=True) - mean*mean).clamp_min(0)
    weight = module.weight / torch.sqrt(variance + module.eps)
    return x * weight + (module.bias - mean * weight)


class DoubleSpaces(PrinSubspace):
    """The upstream stored-weight and feature-energy criteria at native FP64 precision."""
    def _update_prin_subspace(self, mat_list, layers, threshold):
        x = mat_list[0]
        if not layers:
            u, s, _ = exact_svd(x)
            energy = s.square()
            n = max(1, int((torch.cumsum(energy / energy.sum(), 0) < threshold).sum()))
            layers.append(u[:, :n].contiguous())
            return
        basis = layers[0]
        residual = x - (basis @ basis.T) @ x
        u, s, _ = exact_svd(residual)
        energy = s.square()
        total = x.square().sum()
        if total == 0:
            return
        remaining = (total-energy.sum()) / total
        n = 0
        while n < len(s) and remaining < threshold:
            remaining += energy[n] / total
            n += 1
        layers[0] = torch.cat((basis, u[:, :n]), 1)[:, :basis.shape[0]].contiguous()


class Projection(nn.Module):
    def __init__(self, weight, bias):
        super().__init__()
        self.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)
        self.bias = nn.Parameter(bias.detach(), requires_grad=False)
        self.adapter = None
        self.collect = False
        self.active = False

    def forward(self, x):
        base = F.linear(x, self.weight, self.bias)
        if self.collect:
            self.adapter.accumulate_features(x)
        return base + self.adapter(x) if self.active else base


class Attention(nn.Module):
    def __init__(self, original, causal):
        super().__init__()
        for name, w, b in zip("qkv", original.in_proj_weight.chunk(3), original.in_proj_bias.chunk(3)):
            setattr(self, name, Projection(w, b))
        self.o = Projection(original.out_proj.weight, original.out_proj.bias)
        self.causal = causal

    def forward(self, x):
        seq, batch, width = x.shape
        heads = width // 64
        def split(z):
            return z.reshape(seq, batch, heads, 64).permute(1, 2, 0, 3)
        q, k, v = (split(mod(x)) for mod in (self.q, self.k, self.v))
        if q.dtype == torch.float64:
            scores = (q * (64 ** -0.5)) @ k.transpose(-1, -2)
            if self.causal:
                mask = torch.ones(seq, seq, dtype=torch.bool).triu(1)
                scores = scores.masked_fill(mask, float("-inf"))
            exp = (scores - scores.amax(-1, keepdim=True)).exp()
            mixed = (exp / exp.sum(-1, keepdim=True)) @ v
        else:
            mixed = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        mixed = mixed.permute(2, 0, 1, 3).reshape(seq, batch, width)
        return self.o(mixed)


class Engine:
    def __init__(self, args):
        self.args = args
        self.dtype = torch.float64 if getattr(args, "precision", "float32") == "float64" else torch.float32
        self.lazy_pixels = self.dtype == torch.float64 and args.first == 0
        self.projs = {}
        self.bases = {}
        self.compact = {}
        self.d = {}
        with np.load(args.inputs, allow_pickle=False) as z:
            for key in z:
                self.d[key] = torch.from_numpy(z[key])
        for key in ("tokens", "y_train", "y_test", "task_train", "task_test"):
            self.d[key] = self.d[key].long()
        counts = [int(torch.unique(self.d["y_train"][self.d["task_train"] == t]).numel()) for t in (0, 1)]
        self.offsets = [0, counts[0], sum(counts)]
        self.max_classes = max(counts)
        state = torch.jit.load(str(args.weights), map_location="cpu").state_dict()
        self.clip = model_api.build_model(state).to(dtype=self.dtype).eval().requires_grad_(False)
        del state
        if self.dtype == torch.float64:
            for layer in self.clip.modules():
                if isinstance(layer, nn.LayerNorm):
                    layer.forward = MethodType(exact_layer_norm, layer)
        self.initial_check = self.original_scores()
        for tower, module in (("vis", self.clip.visual.transformer), ("txt", self.clip.transformer)):
            for i in range(args.first, 12):
                block = module.resblocks[i]
                attention = Attention(block.attn, tower == "txt")
                # Keep the original CLIP residual block, LayerNorm, MLP, and embeddings.
                # Its attention(x) entry point supplies pre-normalized sequence-first features.
                block.attn = attention
                block.attention = attention.forward
                for last in "qkvo":
                    key = f"{tower}.{i}.{last}"
                    self.projs[key] = getattr(attention, last)
        self.initial_input = {}
        with torch.no_grad():
            self.initial_input["txt"] = self.freeze_prefix(self.d["tokens"], "txt")
            if self.lazy_pixels:
                self.clip.token_embedding = nn.Identity()
            for split in ("train", "test"):
                if self.lazy_pixels:
                    continue
                self.initial_input[split] = torch.cat([
                    self.freeze_prefix(x, "vis") for x in self.d[split + "_images"].split(args.batch)], dim=1)
                del self.d[split + "_images"]

    @torch.no_grad()
    def original_scores(self):
        chunks = [self.clip.encode_text(tokens) for tokens in self.d["tokens"][:self.offsets[1]].split(8)]
        scores = self.clip.logit_scale.exp() * F.normalize(
            self.clip.encode_image(self.d["test_images"][:2]), dim=-1) @ F.normalize(
                torch.cat(chunks), dim=-1).T
        return scores.detach().clone()

    def freeze_prefix(self, inputs, tower):
        if tower == "vis":
            visual = self.clip.visual
            x = visual.conv1(inputs.to(self.dtype)).flatten(2).transpose(1, 2)
            c = visual.class_embedding.expand(x.shape[0], 1, -1)
            x = visual.ln_pre(torch.cat([c, x], dim=1) + visual.positional_embedding)
            blocks = visual.transformer.resblocks
        else:
            x = self.clip.token_embedding(inputs) + self.clip.positional_embedding
            blocks = self.clip.transformer.resblocks
        x = x.transpose(0, 1)
        for i in range(self.args.first):
            x = blocks[i](x)
        return x.detach()

    def embed(self, tower, x, ids=None):
        clip = self.clip
        transformer = clip.transformer if tower == "txt" else clip.visual.transformer
        for block in transformer.resblocks[self.args.first:]:
            if self.dtype == torch.float64 and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        if tower == "txt":
            x = clip.ln_final(x.transpose(0, 1))[torch.arange(x.shape[1]), ids.argmax(-1)]
            result = x @ clip.text_projection
        else:
            result = clip.visual.ln_post(x[0]) @ clip.visual.proj
        if self.dtype == torch.float64:
            return result / (result*result).sum(-1, keepdim=True).sqrt()
        return F.normalize(result, dim=-1)

    def vision_input(self, split, row):
        if self.lazy_pixels:
            with torch.no_grad():
                return self.freeze_prefix(self.d[split + "_images"][row], "vis")
        return self.initial_input[split][:, row]

    def text(self, task, collect=False):
        idx = slice(self.offsets[task], self.offsets[task + 1])
        tokens = self.d["tokens"][idx]
        x = self.initial_input["txt"][:, idx]
        if self.max_classes > 4 and not collect:
            x = x[:int(tokens.argmax(1).max().item()) + 1]
        return self.embed("txt", x, tokens)

    def scores(self, split, row, text):
        image = self.embed("vis", self.vision_input(split, row))
        return (self.clip.logit_scale.exp() * image) @ text.T

    def train_loss(self, row, task):
        return F.cross_entropy(self.scores("train", row, self.text(task)), self.d["y_train"][row] - self.offsets[task])

    @torch.no_grad()
    def evaluate(self):
        n = self.d["y_test"].numel()
        raw = torch.full((n, self.max_classes), -1e4, dtype=self.dtype)
        result = []
        for task in (0, 1):
            rows = torch.nonzero(self.d["task_test"] == task).flatten()
            embed = self.text(task)
            width = self.offsets[task+1] - self.offsets[task]
            for row in rows.split(self.args.batch):
                raw[row, :width] = self.scores("test", row, embed)
            y = self.d["y_test"][rows] - self.offsets[task]
            correct = int((raw[rows, :width].argmax(-1) == y).sum().item())
            result.append({"correct": correct, "n": len(rows), "accuracy": correct / len(rows),
                           "loss": F.cross_entropy(raw[rows, :width], y).item()})
        return raw.numpy(), result

    def pretrain_spaces(self):
        for key, mod in self.projs.items():
            store_type = DoubleSpaces if self.dtype == torch.float64 else PrinSubspace
            store = store_type([key], lambda _: None)
            cutoff = 0.85 if key.startswith("vis.") else 0.20
            store.update_prin_subspace({key: [mod.weight]}, {key: cutoff})
            # Slicing the upstream U can otherwise retain the full matrix behind a narrow basis.
            store.prin_subspace_dict[key][0] = store.prin_subspace_dict[key][0].contiguous()
            self.bases[key] = store

    def calibrate(self, rows, task):
        for mod in self.projs.values():
            mod.weight.requires_grad_(True)
        for i, row in enumerate(rows):
            (self.train_loss(row, task) / len(rows)).backward()
            if len(rows) >= 10 and (i+1) % 10 == 0:
                print(f"calibration task={task} batch={i+1}/{len(rows)}", flush=True)
        for key, mod in self.projs.items():
            mod.weight.requires_grad_(False)
            grad_t = mod.weight.grad.detach().T
            basis = self.bases[key].prin_subspace_dict[key][0]
            residual = grad_t - (basis @ basis.T) @ grad_t if self.args.stable_tail else grad_t - basis @ (basis.T @ grad_t)
            if self.args.factorization == "author":
                u, s, v = torch.svd_lowrank(residual, q=4 * self.args.rank, niter=4)
                vt = v.T
            else:
                u, s, vt = exact_svd(residual)
            rank = self.args.rank
            a = u[:, :rank]
            signs = a[a.abs().argmax(0), torch.arange(rank)].sign()
            signs = torch.where(signs == 0, torch.ones_like(signs), signs)
            a0 = a * signs
            b0 = (vt[:rank] * s[:rank, None]) * signs[:, None]
            if self.args.stable_tail:
                a_np, b_np = stable_factors(u.numpy(), s.numpy(), vt.numpy(), basis.numpy(), residual.numpy(), rank)
                a0, b0 = torch.from_numpy(a_np), torch.from_numpy(b_np)
            adapter = KeepLoRA(mod.weight.shape[1], mod.weight.shape[0],
                               r=rank, lora_alpha=1, use_rslora=False, dtype=self.dtype)
            if self.dtype == torch.float64:
                adapter.num_accumulated_samples = adapter.num_accumulated_samples.double()
            with torch.no_grad():
                adapter.lora_A.copy_(a0)
                adapter.lora_B.copy_(b0)
                mod.weight.sub_(adapter.get_delta_weight())
            mod.adapter = adapter
            self.compact[f"t{task}.{key}.a"] = adapter.lora_A.detach().numpy().copy()
            self.compact[f"t{task}.{key}.b0"] = adapter.lora_B.detach().numpy().copy()
            mod.active = True
            mod.weight.grad = None

    @torch.no_grad()
    def merge_and_accumulate(self, rows, task, save_stage=True):
        changes = {}
        for key, mod in self.projs.items():
            initial = torch.from_numpy(self.compact[f"t{task}.{key}.b0"])
            delta_b = mod.adapter.lora_B.detach() - initial
            self.compact[f"t{task}.{key}.db"] = delta_b.numpy().copy()
            changes[key] = ((mod.adapter.lora_A @ delta_b) / self.args.rank).norm().item()
            mod.weight.add_(mod.adapter.get_delta_weight())
            mod.active = False
            mod.collect = self.dtype != torch.float64 or key[-1] not in "kv"
        if self.dtype == torch.float64 and save_stage:
            np.savez_compressed(self.args.out / f"task{task}_factors.npz", **{
                key: value for key, value in self.compact.items() if key.startswith(f"t{task}.")})
        self.text(task, collect=True)
        for row in rows:
            self.embed("vis", self.vision_input("train", row))
        memory = {k: m.adapter.accumulated_feature_matrix for k, m in self.projs.items() if m.collect}
        for key, mod in self.projs.items():
            mod.collect = False
            store = self.bases[key]
            source = key if key in memory else key[:-1] + "q"
            store.update_prin_subspace({key: [memory[source]]}, {key: 0.99})
            mod.adapter = None
        return changes

    @torch.no_grad()
    def restore_domain_zero(self, path):
        with np.load(path, allow_pickle=False) as saved:
            factors = {k: saved[k] for k in saved}
        for key, mod in self.projs.items():
            adapter = KeepLoRA(mod.weight.shape[1], mod.weight.shape[0], self.args.rank, 1, dtype=self.dtype)
            if self.dtype == torch.float64:
                adapter.num_accumulated_samples = adapter.num_accumulated_samples.double()
            stem = f"t0.{key}."
            adapter.lora_A.copy_(torch.from_numpy(factors[stem+"a"]))
            initial = torch.from_numpy(factors[stem+"b0"])
            adapter.lora_B.copy_(initial)
            mod.weight.sub_(adapter.get_delta_weight())
            adapter.lora_B.copy_(initial + torch.from_numpy(factors[stem+"db"]))
            mod.adapter = adapter
        self.compact.update(factors)
        rows = torch.nonzero(self.d["task_train"] == 0).flatten().split(self.args.batch)
        self.merge_and_accumulate(rows, 0, save_stage=False)
        self.compact.update(factors)

    def ranks(self):
        return {k: self.bases[k].prin_subspace_dict[k][0].shape[1] for k in self.projs}

    def load(self, archive):
        with np.load(archive, allow_pickle=False) as z, torch.no_grad():
            for key, mod in self.projs.items():
                mod.weight.copy_(torch.from_numpy(z[key]))

    def save(self, path):
        np.savez_compressed(path, **{key: mod.weight.detach().numpy() for key, mod in self.projs.items()})

    @torch.no_grad()
    def load_compact(self, path):
        with np.load(path, allow_pickle=False) as z:
            for t in (0, 1):
                for key, mod in self.projs.items():
                    a = torch.from_numpy(z[f"t{t}.{key}.a"])
                    b0 = torch.from_numpy(z[f"t{t}.{key}.b0"])
                    db = torch.from_numpy(z[f"t{t}.{key}.db"])
                    mod.weight.sub_(((a @ b0) / self.args.rank).T)
                    mod.weight.add_(((a @ (b0 + db)) / self.args.rank).T)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def train(engine, args):
    start = time.perf_counter()
    result = {"torch": torch.__version__, "device": "cpu", "cuda_available": torch.cuda.is_available(),
              "threads": args.threads, "first": args.first, "rank": args.rank, "batch": args.batch,
              "epochs": args.epochs, "number_of_projections": len(engine.projs),
              "steps": [], "stage_evaluations": [], "task_stats": []}
    result["class_offsets"] = engine.offsets
    result["factorization"] = args.factorization
    result["precision"] = args.precision
    result["stable_tail"] = args.stable_tail
    result["trainable_b_parameters"] = sum(mod.weight.shape[0] * args.rank for mod in engine.projs.values())
    tasks = (0, 1)
    if args.resume_after_domain0:
        result = json.loads((args.out / "logs.json").read_text(encoding="utf-8"))
        if (result["rank"], result["precision"], result["first"], result["class_offsets"]) != (
                args.rank, args.precision, args.first, engine.offsets):
            raise ValueError("The saved first domain uses a different experiment configuration")
        if len(result["stage_evaluations"]) != 2 or len(result["task_stats"]) != 1:
            raise ValueError("Resume requires exactly one completed domain")
        with np.load(args.out/"eval.npz", allow_pickle=False) as ev:
            evidence = {k: ev[k] for k in ev}
        engine.pretrain_spaces()
        engine.restore_domain_zero(args.out/"task0_factors.npz")
        if engine.ranks() != result["task_stats"][0]["rank_after"]:
            raise ValueError("Reconstructed first-domain protection ranks differ from checkpoint")
        start -= result["elapsed_seconds"]
        print("Restored first-domain factors and all protection ranks", flush=True)
        tasks = (1,)
    else:
        logits, scores = engine.evaluate()
        zero_error = float(np.abs(logits[:2] - engine.initial_check.numpy()).max())
        if zero_error > .001:
            raise ValueError(f"Adaptable forward differs from untouched CLIP at initialization: {zero_error}")
        result["zero_shot_original_max_logit_error"] = zero_error
        result["stage_evaluations"].append(scores)
        evidence = {"initial_logits": logits}
        print("initial", scores, "original_error", zero_error, flush=True)
        engine.pretrain_spaces()
    for task in tasks:
        task_start = time.perf_counter()
        rows = torch.nonzero(engine.d["task_train"] == task).flatten().split(args.batch)
        ranks = engine.ranks()
        engine.calibrate(rows, task)
        gc.collect()
        print("initialized", task, "projections", len(ranks), "elapsed_s", round(time.perf_counter()-start, 1), flush=True)
        trainables = [mod.adapter.lora_B for mod in engine.projs.values()]
        opt = torch.optim.AdamW(trainables, lr=args.lr, weight_decay=.01)
        cyc = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(rows))
        losses = []
        for epoch in range(args.epochs):
            for b, row in enumerate(rows):
                opt.zero_grad(set_to_none=True)
                value = engine.train_loss(row, task)
                value.backward()
                loss = value.item()
                losses.append(loss)
                result["steps"].append({"task": task, "epoch": epoch+1, "batch": b+1, "loss": loss,
                                        "lr": opt.param_groups[0]["lr"], "beta1": opt.param_groups[0]["betas"][0]})
                opt.step()
                cyc.step()
                print(f"task={task} epoch={epoch+1} batch={b+1} loss={loss:.8f}", flush=True)
        del opt, trainables, cyc
        if engine.dtype == torch.float64:
            write_json(args.out / f"task{task}_steps.json", result["steps"])
        changes = engine.merge_and_accumulate(rows, task)
        logits, scores = engine.evaluate()
        result["stage_evaluations"].append(scores)
        result["task_stats"].append({"task": task, "rank_before": ranks, "rank_after": engine.ranks(),
                                     "update_norm": changes, "elapsed_s": time.perf_counter() - task_start,
                                     "first_loss": losses[0], "last_loss": losses[-1]})
        evidence[f"task{task}_losses"] = np.asarray(losses)
        evidence[f"task{task}_logits"] = logits
        result["elapsed_seconds"] = time.perf_counter() - start
        if engine.max_classes > 4:
            for stage in ("initial", *[f"task{i}" for i in range(task+1)]):
                for domain in (0, 1):
                    width = engine.offsets[domain+1] - engine.offsets[domain]
                    mask = engine.d["task_test"].numpy() == domain
                    evidence[f"{stage}_logits_d{domain}"] = evidence[f"{stage}_logits"][mask, :width]
        print("stage", task, scores, "elapsed_s", round(result["elapsed_seconds"], 1), flush=True)
        write_json(args.out / "logs.json", result)
        np.savez_compressed(args.out / "eval.npz", **evidence)
    engine.save(args.out / "checkpoints.npz")
    np.savez_compressed(args.out / "adapters.npz", **engine.compact)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "test", "probe"], nargs="?", default="train")
    parser.add_argument("--weights", type=Path, default=ROOT / "data/raw/ViT-B-16.pt")
    parser.add_argument("--inputs", type=Path, default=ROOT / "data/multilayer/inputs.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "results/multilayer/torch")
    parser.add_argument("--first", type=int, default=0, choices=range(12))
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--factorization", choices=("exact", "author"), default="exact")
    parser.add_argument("--precision", choices=("float32", "float64"), default="float32")
    parser.add_argument("--stable-tail", action="store_true")
    parser.add_argument("--resume-after-domain0", action="store_true")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--lr", type=float, default=.001)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    args.out.mkdir(parents=True, exist_ok=True)
    engine = Engine(args)
    if args.action == "train":
        train(engine, args)
    elif args.action == "probe":
        rows = torch.nonzero(engine.d["task_train"] == 0).flatten()[:2]
        layers = list(engine.projs.values())
        for layer in layers:
            layer.weight.requires_grad_(True)
        loss = engine.train_loss(rows, 0)
        gradients = torch.autograd.grad(loss, [layer.weight for layer in layers])
        norms = {k: g.norm().item() for k, g in zip(engine.projs, gradients)}
        if not all(torch.isfinite(g).all() and g.dtype == engine.dtype for g in gradients):
            raise ValueError("Invalid probe gradient")
        with torch.no_grad():
            orig_delta = float((engine.scores("test", rows, engine.text(0)) - engine.initial_check).abs().max())
        data = {"loss": loss.item(), "dtype": str(loss.dtype), "projections": len(norms),
                "test_original_score_delta": orig_delta, "gradient_norms": norms}
        write_json(args.out / "probe.json", data)
        print("probe", loss.item(), len(norms), float(orig_delta), flush=True)
    else:
        if args.compact:
            engine.load_compact(args.out / "adapters.npz")
        else:
            engine.load(args.out / "checkpoints.npz")
        logits, scores = engine.evaluate()
        with np.load(args.out / "eval.npz") as z:
            maximum = float(np.abs(logits - z["task1_logits"]).max())
        np.save(args.out / ("reload_compact_logits.npy" if args.compact else "reload_logits.npy"), logits)
        write_json(args.out / ("retest_compact.json" if args.compact else "retest.json"),
                   {"stage_evaluations": scores, "reload_max_logit_error": maximum})
        print(scores, "reload_max_logit_error", maximum)
        if maximum > (.001 if args.compact else 1e-5):
            raise RuntimeError("Reload test failed")


if __name__ == "__main__":
    main()

