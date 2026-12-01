"""Train and test the first (Aircraft) stage of KeepLoRA MTIL Order I in Jittor."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[2]
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["inspect", "train", "test"])
    p.add_argument("--data", type=Path, default=HERE / "fgvc-aircraft-2013b" / "data")
    p.add_argument("--project", type=Path, default=PREVIOUS)
    p.add_argument("--kernel", type=Path, default=HERE.parent / "计图训练内核")
    p.add_argument("--weights", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--batch", type=int, default=64, help="Logical batch size")
    p.add_argument("--micro", type=int, default=2, help="Images per gradient pass")
    p.add_argument("--text-chunk", type=int, default=8)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--first", type=int, default=0, choices=range(12))
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--limit-test", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--order", type=Path, help="NPZ row permutations: calibration and epoch_1 through epoch_N")
    p.add_argument("--checkpoint-every", type=int, default=1, help="Logical batches per atomic checkpoint")
    a = p.parse_args()
    a.weights = a.weights or a.project / "data" / "clip_weights.npz"
    if min(a.batch, a.micro, a.text_chunk, a.epochs, a.rank, a.checkpoint_every) < 1:
        p.error("Batch, chunk, rank, epochs and checkpoint interval must be positive")
    if min(a.limit_train, a.limit_test) < 0 or a.rank > 128:
        p.error("Negative limits or rank greater than 128 are unsupported")
    return a


def atomic_npz(path, arrays):
    temp = path.with_name(path.name + ".part")
    with temp.open("wb") as output:
        np.savez(output, **arrays)
    os.replace(temp, path)


def atomic_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def split_rows(data, part, names, limit):
    rows = []
    idx = {v: i for i, v in enumerate(names)}
    for line in (data / f"images_variant_{part}.txt").read_text(encoding="utf-8").splitlines():
        code, category = line.split(" ", 1)
        rows.append((code, idx[category]))
    if not rows or len({r[0] for r in rows}) != len(rows):
        raise ValueError(f"Invalid {part} manifest")
    if limit and limit < len(rows):
        # Keep text vocabulary and prompt columns fixed even in a small diagnostic.
        chosen = np.sort(np.random.default_rng(20261129).choice(len(rows), limit, replace=False))
        rows = [rows[int(i)] for i in chosen]
    for image, _ in rows:
        if not (data / "images" / (image + ".jpg")).is_file():
            raise FileNotFoundError(data / "images" / (image + ".jpg"))
    return rows


def load_tokens(project, names):
    source = project / "upstream" / "MTIL" / "clip" / "simple_tokenizer.py"
    spec = importlib.util.spec_from_file_location("aircraft_clip_tokenizer", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tokenizer = module.SimpleTokenizer()
    prompts = [f"a photo of a {name.replace('_', ' ')}, a type of aircraft." for name in names]
    ids = np.zeros((len(names), 77), dtype=np.int32)
    for i, prompt in enumerate(prompts):
        seq = [tokenizer.encoder["<|startoftext|>"]] + tokenizer.encode(prompt) + [tokenizer.encoder["<|endoftext|>"]]
        if len(seq) > 77:
            raise ValueError(prompt)
        ids[i, :len(seq)] = seq
    return ids, prompts


def load_orders(a, n):
    keys = ["calibration"] + [f"epoch_{i+1}" for i in range(a.epochs)]
    if a.order:
        with np.load(a.order, allow_pickle=False) as f:
            orders = {k: f[k] for k in keys}
    else:
        rng = np.random.default_rng(a.seed)
        orders = {k: rng.permutation(n) for k in keys}
    for key, order in orders.items():
        if order.dtype.kind not in "iu" or not np.array_equal(np.sort(order), np.arange(n)):
            raise ValueError(f"Incomplete or invalid row permutation: {key}")
    return orders


def preprocess(path):
    with Image.open(path) as img:
        w, h = img.size
        size = (224, int(h * 224 / w)) if w <= h else (int(w * 224 / h), 224)
        if img.size != size:
            img = img.resize(size, Image.Resampling.BICUBIC)
        x, y = round((size[0] - 224) / 2), round((size[1] - 224) / 2)
        img = img.crop((x, y, x + 224, y + 224)).convert("RGB")
        return np.ascontiguousarray(((np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1))


def setup(a):
    names = (a.data / "variants.txt").read_text(encoding="utf-8").splitlines()
    if len(names) != 100 or len(set(names)) != 100:
        raise ValueError("Expected FGVC-Aircraft's 100 unique variant names")
    train = split_rows(a.data, "train", names, a.limit_train)
    test = split_rows(a.data, "test", names, a.limit_test)
    if set(i for i, _ in train) & set(i for i, _ in test):
        raise ValueError("Training and test IDs overlap")
    if len(train) < a.batch:
        raise ValueError("Calibration needs at least one complete logical batch")
    ids, prompts = load_tokens(a.project, names)
    orders = load_orders(a, len(train))
    key_hash = hashlib.sha256()
    for x in orders.values():
        key_hash.update(np.ascontiguousarray(x, dtype="<i8").tobytes())
    ml = a.project / "experiments" / "multilayer"
    inputs = [a.weights, a.kernel / "official_init.py", Path(__file__), ml / "jittor_towers.py",
              a.project / "jittor_model.py", a.project / "frozen_clip.py"]
    profile = dict(model="CLIP ViT-B/16", task="MTIL Order I / Aircraft stage 1", classes=len(names),
                   image_ids_train=[r[0] for r in train], image_ids_test=[r[0] for r in test],
                   train_targets=[r[1] for r in train], test_targets=[r[1] for r in test],
                   prompts=prompts, token_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                   sha256={p.name:sha(p) for p in inputs}, order_sha256=key_hash.hexdigest(),
                   seed=a.seed, device=a.device, precision="float32",
                   batch=a.batch, micro=a.micro, text_chunk=a.text_chunk, epochs=a.epochs,
                   rank=a.rank, first=a.first, calibration_batches=len(train)//a.batch,
                   steps_per_epoch=math.ceil(len(train)/a.batch), calibration_drops_tail=True,
                   weight_thresholds=dict(vision=.85, text=.2),
                   protocol=(a.first==0 and a.rank==16 and a.batch==64 and a.epochs==10 and
                             len(train)==3334 and len(test)==3333 and a.seed==42))
    a.out.mkdir(parents=True, exist_ok=True)
    record = a.out / "manifest.json"
    if record.exists():
        if json.loads(record.read_text(encoding="utf-8")) != profile:
            raise ValueError(f"Existing manifest has different input or settings: {a.out}")
    else:
        atomic_json(record, profile)
    if not (a.out / "order.npz").exists():
        atomic_npz(a.out / "order.npz", orders)
    print(f"Aircraft | train {len(train)}, test {len(test)}, 100 classes | {profile['calibration_batches']} calibration batches; {profile['steps_per_epoch']} training steps/epoch | paper hyperparameters+splits: {profile['protocol']}", flush=True)
    return train, test, ids, orders


def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i+n]


def fixed(v):
    return v.detach().stop_grad().sync()


def label(k):
    return ".".join(map(str, k))


class Stage:
    def __init__(self, a, data):
        import jittor as jt
        from jittor_towers import DualTower
        self.jt, self.a = jt, a
        jt.flags.use_cuda = int(a.device == "cuda")
        jt.set_global_seed(a.seed)
        self.train, self.test, ids, self.orders = data
        self.model = DualTower(a.weights, a.first)
        self.model.trim_text = True
        self.keys = list(self.model.weights)
        self.ends = ids.argmax(axis=1).astype(np.int32)
        with jt.no_grad():
            token_groups = [fixed(self.model.prepare(jt.array(ids[g]), "t")) for g in self.text_groups()]
            self.tokens = fixed(jt.concat(token_groups, dim=0))
        self.scale = fixed(self.model.weight("logit_scale").exp())

    def pixels(self, rows, idx):
        images = [preprocess(self.a.data / "images" / (rows[int(i)][0] + ".jpg")) for i in idx]
        return self.model.prepare(self.jt.array(np.stack(images)), "v")

    def text_groups(self):
        return chunks(np.arange(len(self.ends)), self.a.text_chunk)

    def text_features(self, weights, adapters, group):
        return self.model.tail(self.tokens[int(group[0]):int(group[-1])+1], "t", weights, adapters, end=self.ends[group])

    def frozen_text(self, weights, adapters=None):
        with self.jt.no_grad():
            parts = [fixed(self.text_features(weights, adapters, g)) for g in self.text_groups()]
            return fixed(self.jt.concat(parts, dim=0))

    def parent_gradient(self, rows, weights, adapters, params, text_cache=None):
        # Sum image gradients and the derivative of the loss w.r.t. all 100 text embeddings.
        # Recompute each text chunk with that derivative; class normalization still spans all 100.
        jt = self.jt
        from jittor import nn
        if text_cache is None:
            text_cache = self.frozen_text(weights, adapters)
        vk = [k for k in self.keys if k[0]=="v"]
        tk = [k for k in self.keys if k[0]=="t"]
        words = text_cache.detach().start_grad()
        sums = {k: np.zeros(tuple(params[k].shape), np.float32) for k in self.keys}
        text_grad = np.zeros(tuple(words.shape), np.float32)
        loss_sum = 0.
        for ix in chunks(rows, self.a.micro):
            images = self.model.tail(self.pixels(self.train, ix), "v", weights, adapters)
            logits = (self.scale * images) @ words.transpose(0,1)
            targets = jt.array(np.array([self.train[int(i)][1] for i in ix], np.int32))
            loss = nn.cross_entropy_loss(logits, targets) * (len(ix) / len(rows))
            grads = jt.grad(loss, [params[k] for k in vk] + [words])
            values = [v.numpy() for v in grads]
            for k,g in zip(vk, values[:-1]):
                sums[k] += g
            text_grad += values[-1]
            loss_sum += loss.item()
            del loss, logits, images, targets, grads, values
        for group in self.text_groups():
            features = self.text_features(weights, adapters, group)
            objective = (features * jt.array(text_grad[group])).sum()
            grads = jt.grad(objective, [params[k] for k in tk])
            for k,g in zip(tk, grads):
                sums[k] += g.numpy()
            del grads, features, objective
        if not np.isfinite(loss_sum) or not all(np.isfinite(v).all() for v in sums.values()):
            raise FloatingPointError("Nonfinite loss or attention gradient")
        return loss_sum, sums

    def calibration(self):
        a, jt = self.a, self.jt
        count = len(self.train) // a.batch
        p = a.out / "calibration.npz"
        sums = {}
        done = 0
        if p.exists():
            with np.load(p, allow_pickle=False) as old:
                done=int(old["done"])
                sums={k:old[label(k)] for k in self.keys}
        if done < count:
            params = {k:v.detach().start_grad() for k,v in self.model.weights.items()}
            text = self.frozen_text(params)
            for j in range(done,count):
                indices=self.orders["calibration"][j*a.batch:(j+1)*a.batch]
                loss, gs=self.parent_gradient(indices,params,None,params,text)
                for k in self.keys:
                    if k not in sums:
                        sums[k] = gs[k].copy()
                    else:
                        sums[k] += gs[k]
                if (j+1)%a.checkpoint_every == 0 or j+1==count:
                    atomic_npz(p, {**{label(k):v for k,v in sums.items()}, "done":j+1})
                print(f"Calibration {j+1}/{count} loss={loss:.7f}", flush=True)
        return {k: v / count for k,v in sums.items()}

    def initial(self):
        from jittor_model import protected_pretrained_basis
        from official_init import projected_init
        p = self.a.out / "initial.npz"
        if p.exists():
            return
        grads=self.calibration()
        factors = {}
        rng=np.random.default_rng(self.a.seed)
        for k,w in self.model.weights.items():
            basis=protected_pretrained_basis(w, .85 if k[0]=="v" else .2)
            sketch=rng.standard_normal((w.shape[1],4*self.a.rank),dtype=np.float32)
            adapter=projected_init(self.jt.array(grads.pop(k)), basis, self.a.rank, self.jt.array(sketch))
            factors[label(k)+".A"] = adapter.a.numpy().copy()
            factors[label(k)+".B0"] = adapter.b.numpy().copy()
        atomic_npz(p,factors)

    def restore(self, training):
        from jittor_model import AdamW
        from official_init import InitializedAdapter
        jt=self.jt
        base, adapters, opts={}, {}, {}
        with np.load(self.a.out/"initial.npz", allow_pickle=False) as f:
            for k,w in self.model.weights.items():
                key=label(k)
                adapter=InitializedAdapter(jt.zeros((1,)),jt.array(f[key+".A"]),jt.array(f[key+".B0"]))
                base[k]=fixed(w-adapter.delta())
                adapters[k]=adapter
                if training:
                    opts[k]=AdamW(adapter.b)
        file=self.a.out/"training.npz"
        steps, losses = 0, []
        if file.exists():
            with np.load(file,allow_pickle=False) as f:
                steps=int(f["step"])
                losses=f["losses"].tolist()
                if steps != len(losses):
                    raise ValueError("Training checkpoint is inconsistent")
                for k in self.keys:
                    key=label(k)
                    adapters[k].b=jt.array(f[key+".B"]).start_grad()
                    if training:
                        opts[k].m=fixed(jt.array(f[key+".m"]))
                        opts[k].v=fixed(jt.array(f[key+".v"]))
                        opts[k].t=steps
        return base, adapters, opts, steps, losses

    def train_stage(self):
        from jittor_model import one_cycle
        self.initial()
        base, adapters, opts, done, losses=self.restore(True)
        a=self.a
        batches=math.ceil(len(self.train)/a.batch)
        total=batches*a.epochs
        for step in range(done,total):
            epoch, minibatch=divmod(step,batches)
            rows=self.orders[f"epoch_{epoch+1}"][minibatch*a.batch:(minibatch+1)*a.batch]
            params={k:adapters[k].b for k in self.keys}
            loss, gradients=self.parent_gradient(rows,base,adapters,params)
            lr,beta=one_cycle(step,total,.001)
            for k in self.keys:
                adapters[k].b=opts[k].step(params[k], self.jt.array(gradients[k]), lr,beta)
            losses.append(loss)
            if (step+1)%a.checkpoint_every==0 or step+1==total:
                saved={"step":step+1,"losses":np.asarray(losses,np.float64)}
                for k in self.keys:
                    key=label(k)
                    saved.update({key+".B":adapters[k].b.numpy(),key+".m":opts[k].m.numpy(),key+".v":opts[k].v.numpy()})
                atomic_npz(a.out/"training.npz",saved)
            print(f"Epoch {epoch+1}/{a.epochs} step {step+1}/{total} loss={loss:.7f} lr={lr:.8g}",flush=True)
        if done < total:
            sample = np.arange(min(len(self.test), 8))
            with self.jt.no_grad():
                words = self.frozen_text(base, adapters)
                live = []
                for rows in chunks(sample, self.a.micro):
                    x = self.model.tail(self.pixels(self.test, rows), "v", base, adapters)
                    live.append(((self.scale*x) @ words.transpose(0,1)).numpy())
            atomic_npz(a.out/"live_logits.npz", {"rows":sample,"scores":np.concatenate(live)})

    def evaluate(self):
        base, adapters, _, steps, _=self.restore(False)
        if steps != math.ceil(len(self.train)/self.a.batch)*self.a.epochs:
            raise ValueError("Aircraft training checkpoint is incomplete")
        w={k:fixed(base[k]+adapters[k].delta()) for k in self.keys}
        words=self.frozen_text(w)
        with self.jt.no_grad():
            predictions=[]
            prefix=[]
            for rows in chunks(np.arange(len(self.test)),self.a.micro):
                embeds=self.model.tail(self.pixels(self.test, rows),"v",w)
                scores=((self.scale * embeds) @ words.transpose(0,1)).numpy()
                if not np.isfinite(scores).all():
                    raise FloatingPointError("Nonfinite evaluation scores")
                predictions.extend(scores.argmax(1).tolist())
                if rows[0]<8:
                    prefix.append(scores[:max(0,8-int(rows[0]))])
        y=np.array([r[1] for r in self.test])
        count=int((np.array(predictions)==y).sum())
        atomic_npz(self.a.out/"test_predictions.npz", {"predictions":predictions,"targets":y,"ids":[r[0] for r in self.test]})
        change={}
        with np.load(self.a.out/"initial.npz",allow_pickle=False) as initial:
            for k in self.keys:
                change[label(k)]=float(np.linalg.norm(adapters[k].b.numpy()-initial[label(k)+".B0"]))
        if not all(np.isfinite(v) for v in change.values()) or not any(v>0 for v in change.values()):
            raise RuntimeError("Merged stage contains no finite parameter update")
        result=dict(task="Aircraft",training_step=steps,n=len(y),correct=count,accuracy_percent=100*count/len(y),
                    updated_B=sum(v>0 for v in change.values()),b_change_l2=change)
        witness=self.a.out/"live_logits.npz"
        if witness.exists():
            with np.load(witness,allow_pickle=False) as old:
                delta=np.abs(np.concatenate(prefix,axis=0)-old["scores"])
                result["reload_max_abs_logit"]=float(delta.max())
                result["reload_rows"]=int(len(delta))
            if result["reload_max_abs_logit"]>0.005:
                raise ArithmeticError(f"Reload error: {result['reload_max_abs_logit']}")
        atomic_json(self.a.out/"test.json",result)
        print(result,flush=True)


def main():
    a=parse_args()
    inputs=setup(a)
    if a.action=="inspect":
        return
    sys.path[:0]=[str(a.project/"experiments"/"multilayer"),str(a.project),str(a.kernel)]
    stage=Stage(a,inputs)
    if a.action=="train":
        stage.train_stage()
    stage.evaluate()


if __name__ == "__main__":
    main()

