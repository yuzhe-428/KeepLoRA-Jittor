"""Extract the two expanded domains' features directly through native Jittor CLIP."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import jittor as jt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from frozen_clip import FrozenCLIP, unit_rows


def atomic_archive(dest, arrays, compress=False):
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as stream:
        (np.savez_compressed if compress else np.savez)(stream, **arrays)
    os.replace(tmp, dest)


def model_constants(model):
    last = "visual.transformer.resblocks.11."
    names = {"weight": last + "attn.out_proj.weight", "bias": last + "attn.out_proj.bias",
             "ln2_w": last + "ln_2.weight", "ln2_b": last + "ln_2.bias",
             "fc_w": last + "mlp.c_fc.weight", "fc_b": last + "mlp.c_fc.bias",
             "proj_w": last + "mlp.c_proj.weight", "proj_b": last + "mlp.c_proj.bias",
             "lnpost_w": "visual.ln_post.weight", "lnpost_b": "visual.ln_post.bias",
             "visual_proj": "visual.proj"}
    values = {k: model.archive[name].astype(np.float32) for k, name in names.items()}
    values["logit_scale"] = np.exp(model.archive["logit_scale"].astype(np.float32))
    return values


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT/"data/expanded")
    cli.add_argument("--weights", type=Path, default=ROOT/"data/clip_weights.npz")
    cli.add_argument("--samples", type=Path, default=ROOT/"results/expanded/samples.json")
    cli.add_argument("--resume", action="store_true")
    opt = cli.parse_args()
    manifest = json.loads(opt.samples.read_text(encoding="utf8"))
    fingerprint = hashlib.sha256(opt.samples.read_bytes()).hexdigest()
    batch_size = 8
    model = FrozenCLIP(opt.weights)
    scratch = opt.data/"jittor_features_progress.npz"
    results = {}
    seen = {0:0,1:0}
    progress = {"train":0,"test":0}
    elapsed = 0
    arrays = {}
    for split in progress:
        samples = manifest["splits"][split]
        length = len(samples["row"])
        arrays[split] = np.load(opt.data/(split+"-pixels.npy"),mmap_mode="r")
        if arrays[split].shape != (length,3,224,224):
            raise ValueError(f"Pixel dimensions and sample manifest disagree for {split}")
        results["y_"+split] = np.array(samples["label"], dtype=np.int64)
        results["task_"+split] = np.array(samples["domain"], dtype=np.int64)
        for key,width in (("x",768),("res",768),("embedding",512)):
            results[key+"_"+split] = np.zeros((length,width), dtype=np.float32)
    if opt.resume and scratch.is_file():
        with np.load(scratch,allow_pickle=False) as saved:
            if saved["manifest"].item() != fingerprint:
                raise ValueError("Sample list changed since the saved progress file")
            progress = {s:int(saved["done_"+s]) for s in progress}
            seen = {d:int(saved["seen"+str(d)]) for d in seen}
            elapsed = float(saved["elapsed"])
            for k in saved.files:
                if k in results or k in ("mem0","mem1"):
                    results[k] = saved[k]
    started = time.perf_counter()
    with jt.no_grad():
        with np.load(opt.data/"raw.npz") as raw:
            tokens = raw["tokens"]
        text = [unit_rows(model.encode_text(tokens[i:i+16])).numpy()
                for i in range(0,len(tokens),16)]
        for split,pixels in arrays.items():
            for i in range(progress[split],len(pixels),batch_size):
                stop = i+batch_size
                domains = results["task_"+split][i:stop]
                if len(domains) != batch_size or not np.all(domains==domains[0]):
                    raise ValueError("Expected eight samples from the same domain")
                image, skip, mixed = model.encode_image(jt.array(np.array(pixels[i:stop])),return_inputs=True)
                if split == "train":
                    mixed_np = mixed.numpy()
                    results["x_"+split][i:stop] = mixed_np[:,0,:]
                    mat = mixed_np.transpose(1,0,2).reshape(-1,mixed_np.shape[-1]).T
                    d = int(domains[0])
                    key = f"mem{d}"
                    if key not in results:
                        results[key] = np.zeros_like(mat)
                    results[key] = (np.float32(seen[d]) * results[key] + mat) / np.float32(seen[d] + mat.shape[1])
                    seen[d] += mat.shape[1]
                else:
                    results["x_"+split][i:stop] = mixed[:,0,:].numpy()
                results["res_"+split][i:stop] = skip.numpy()
                results["embedding_"+split][i:stop] = unit_rows(image).numpy()
                progress[split] = stop
                if stop % 32 == 0 or stop==len(pixels):
                    print(f"{split} {stop}/{len(pixels)}   {time.perf_counter()-started+elapsed:.1f} s",flush=True)
                if stop % 128 == 0 or stop==len(pixels):
                    meta = dict(manifest=fingerprint, elapsed=elapsed+time.perf_counter()-started,
                                seen0=seen[0], seen1=seen[1], done_train=progress["train"],done_test=progress["test"])
                    atomic_archive(scratch,{**results,**meta})
    results.update(model_constants(model))
    results["text_features"] = np.concatenate(text)
    dest = opt.data/"jittor_fixture.npz"
    atomic_archive(dest,results,compress=True)
    report = dict(samples_sha256=fingerprint, elapsed_seconds=elapsed+time.perf_counter()-started,
                  train=progress["train"], test=progress["test"], prompts=len(tokens))
    output = ROOT/"results/expanded/jittor_features.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__=="__main__":
    main()

