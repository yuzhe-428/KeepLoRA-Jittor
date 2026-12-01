"""Train the PyTorch Aircraft reference on one visible CUDA device from the common initializer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "initial", "data", "out", "weights"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stop-at", type=int)
    return parser.parse_args()


def main():
    args = parse()
    project = args.root.resolve()
    aircraft = Path(__file__).resolve().parent
    sys.path[:0] = [str(aircraft), str(project / "experiments/multilayer"), str(project)]
    from full_pair import check_source, exclusive, pixels, score_batches, validate_tokens, verify_orders
    from paired_torch_train import TorchStage
    from train_stage import atomic_json, atomic_npz, sha

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one GPU with CUDA_VISIBLE_DEVICES.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    a = SimpleNamespace(stage=args.initial, jittor=args.initial, data=args.data, weights=args.weights,
                        project=project, out=args.out, smoke=False, test_chunk=64)
    m, names, steps = check_source(a)
    orders = verify_orders(a, m)
    ids = validate_tokens(a, m, names)
    keys = ("batch", "micro", "text_chunk", "epochs", "rank", "first", "seed")
    if [m[k] for k in keys] != [64, 2, 8, 10, 16, 0, 42]:
        raise ValueError("Unexpected Aircraft first-domain settings.")
    code = [Path(__file__), aircraft / "train_stage.py", aircraft / "full_pair.py",
            aircraft / "paired_torch_train.py", project / "experiments/multilayer/torch_reference.py",
            project / "upstream/MTIL/clip/model.py", project / "upstream/MTIL/clip/simple_tokenizer.py"]
    profile = dict(initial_sha256=sha(args.initial / "initial.npz"), order_file_sha256=sha(args.initial / "order.npz"),
                   order_sha256=m["order_sha256"], manifest_sha256=sha(args.initial / "manifest.json"),
                   token_sha256=m["token_sha256"], base_pt_sha256=sha(a.weights),
                   base_npz_sha256=m["sha256"]["clip_weights.npz"], code_sha256={f.name: sha(f) for f in code},
                   steps=steps, device="cuda", visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", "default"), gpu_name=torch.cuda.get_device_name(0),
                   torch_version=str(torch.__version__), precision="float32", **{k: m[k] for k in keys})
    if profile["initial_sha256"] != "bb8721da1e2e1af1b529c575bc61dd919c82bb4b4405caecff8464d8a53483a9" or profile["base_pt_sha256"] != "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f":
        raise ValueError("Incorrect adapter initialization or PyTorch base weights.")
    source = hashlib.sha256(json.dumps(profile, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)

    def new_model():
        torch.manual_seed(m["seed"])
        engine = TorchStage(a, m, ids)
        engine.clip.cuda()
        engine.tokens = engine.tokens.cuda()
        for projection in engine.mods.values():
            projection.adapter.lora_A = projection.adapter.lora_A.cuda()
        params = [p.adapter.lora_B for p in engine.mods.values()]
        if len(params) != 96 or any(p.dtype != torch.float32 or not p.is_cuda for p in params):
            raise ValueError("The complete 96-adapter fp32 CUDA model is required.")
        return engine, params

    def restore_params(engine, state):
        if state["source"] != source or list(state["B"]) != list(engine.mods):
            raise ValueError("Incompatible model checkpoint.")
        with torch.no_grad():
            for key, projection in engine.mods.items():
                value = state["B"][key]
                if value.dtype != torch.float32 or not torch.isfinite(value).all():
                    raise ValueError("Nonfinite or incompatible adapter checkpoint.")
                projection.adapter.lora_B.copy_(value)

    def make_predictor(engine):
        with torch.no_grad():
            words = torch.cat([engine.encode_text_chunk(g) for g in engine.text_groups()])
        @torch.no_grad()
        def predict(images):
            parts = []
            for batch in torch.from_numpy(images).split(m["micro"]):
                vision = F.normalize(engine.clip.encode_image(batch.cuda()), dim=-1)
                parts.append(((engine.clip.logit_scale.exp() * vision) @ words.T).cpu().numpy())
            return np.concatenate(parts)
        return predict

    with exclusive(args.out / ".torch.lock"):
        record = args.out / "input.json"
        evidence = {"source": source, "profile": profile}
        if record.exists() and json.loads(record.read_text()) != evidence:
            raise ValueError("Input evidence differs from this run.")
        atomic_json(record, evidence)
        engine, params = new_model()
        opt = torch.optim.AdamW(params, lr=.001, weight_decay=.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.001, total_steps=steps)
        losses, lrs = [], []
        path = args.out / "torch_checkpoint.pt"
        if path.exists():
            state = torch.load(path, map_location="cpu", weights_only=True)
            restore_params(engine, state)
            opt.load_state_dict(state["optimizer"])
            sched.load_state_dict(state["scheduler"])
            losses, lrs = state["losses"], state["lr"]
            if not (sched.last_epoch == state["step"] == len(losses) == len(lrs) <= steps) or not np.isfinite(losses).all():
                raise ValueError("Inconsistent optimizer and schedule state.")
            print(f"Verified checkpoint and resumed at {state['step']}/{steps}.", flush=True)
            del state
        if args.stop_at is not None and len(losses) >= args.stop_at:
            return
        labels = np.asarray(m["train_targets"])
        for i in range(len(losses), steps):
            epoch, batch = divmod(i, m["steps_per_epoch"])
            rows = orders[f"epoch_{epoch + 1}"][batch * m["batch"]:(batch + 1) * m["batch"]]
            x = torch.from_numpy(pixels(a, m, "train", rows)).cuda()
            y = torch.from_numpy(labels[rows]).long().cuda()
            opt.zero_grad(set_to_none=True)
            loss = engine.backward(x, y, np.arange(len(rows)))
            if not np.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {i + 1}.")
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
            losses.append(loss)
            if (i + 1) % 2 == 0 or i + 1 in (steps, args.stop_at):
                temp = path.with_suffix(".pending.pt")
                # PyTorch 2.1 stores a function in OneCycleLR; the fresh scheduler already has it.
                scheduler_state = {k: v for k, v in sched.state_dict().items() if k != "anneal_func"}
                torch.save(dict(source=source, step=i + 1, B={k:p.adapter.lora_B.detach().cpu() for k,p in engine.mods.items()},
                                optimizer=opt.state_dict(), scheduler=scheduler_state, losses=losses, lr=lrs), temp)
                os.replace(temp, path)
            print(f"GPU1 PyTorch step {i + 1}/{steps} loss={loss:.9f}", flush=True)
            if i + 1 == args.stop_at and len(losses) < steps:
                return
        live_predict = make_predictor(engine)
        scores = score_batches(a, m, source, "torch", live_predict)
        atomic_npz(args.out / "torch_final.npz", dict(**{k:p.adapter.lora_B.detach().cpu().numpy() for k,p in engine.mods.items()},
                                                      losses=np.asarray(losses), lr=np.asarray(lrs), source=source))
        del live_predict, engine, params, opt, sched
        torch.cuda.empty_cache()
        after, _ = new_model()
        saved = torch.load(path, map_location="cpu", weights_only=True)
        restore_params(after, saved)
        sample = np.linspace(0, len(scores) - 1, 8, dtype=int)
        reloaded = make_predictor(after)(pixels(a, m, "test", sample))
        delta = float(np.max(np.abs(scores[sample] - reloaded)))
        same = bool(np.array_equal(reloaded.argmax(1), scores[sample].argmax(1)))
        if not same or not np.isfinite(delta) or delta > .005:
            raise ValueError(f"Final restored prediction check failed: {delta}")
        atomic_json(args.out / "complete.json", dict(status="complete", source=source, steps=steps,
                    test_images=len(scores), projections=96, checkpoint_sha256=sha(path),
                    torch_test_sha256=sha(args.out/"torch_test.npz"), torch_final_sha256=sha(args.out/"torch_final.npz"),
                    reload=dict(passed=True, rows=sample.tolist(), max_abs=delta, top1_equal=same)))
        print(f"Full Aircraft training and {len(scores)} predictions complete.", flush=True)


if __name__ == "__main__":
    main()
