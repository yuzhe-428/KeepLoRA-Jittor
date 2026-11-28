"""Compute all frozen reference features with the original PyTorch CLIP encoder."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from prepare_data import SOURCE_SHA256, cached_cls, check_file, source_module


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--threads",type=int,default=4)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    check_file(args.weights,SOURCE_SHA256["weights"])
    cache=ROOT/"data/expanded"
    out=ROOT/"results/expanded"
    manifest_bytes=(out/"samples.json").read_bytes()
    fingerprint=hashlib.sha256(manifest_bytes).hexdigest()
    manifest=json.loads(manifest_bytes.decode("utf8"))
    chunk_dir=cache/("torch-chunks-"+fingerprint[:16])
    chunk_dir.mkdir(exist_ok=True)
    tokens=torch.from_numpy(np.load(cache/"raw.npz")["tokens"])
    module=source_module(ROOT/"upstream/MTIL/clip/model.py","expanded_clip_model")
    checkpoint=torch.jit.load(str(args.weights),map_location="cpu").state_dict()
    model=module.build_model(checkpoint).float().eval()
    del checkpoint
    v=model.visual
    last=v.transformer.resblocks[-1]
    fields={"weight":last.attn.out_proj.weight,"bias":last.attn.out_proj.bias,
            "ln2_w":last.ln_2.weight,"ln2_b":last.ln_2.bias,
            "fc_w":last.mlp.c_fc.weight,"fc_b":last.mlp.c_fc.bias,
            "proj_w":last.mlp.c_proj.weight,"proj_b":last.mlp.c_proj.bias,
            "lnpost_w":v.ln_post.weight,"lnpost_b":v.ln_post.bias,"visual_proj":v.proj}
    data={k:t.detach().numpy() for k,t in fields.items()}
    reused={"train":0,"test":0}
    start_time=time.perf_counter()
    with torch.inference_mode():
        data["text_features"]=F.normalize(torch.cat([model.encode_text(t) for t in tokens.split(16)]),dim=-1).numpy()
        data["logit_scale"]=model.logit_scale.exp().numpy()
        for split in ("train","test"):
            image=np.load(cache/(split+"-pixels.npy"),mmap_mode="r")
            y=np.asarray(manifest["splits"][split]["label"]); task=np.asarray(manifest["splits"][split]["domain"])
            data["task_"+split], data["y_"+split] = task, y
            blocks=[]
            for start in range(0,len(y),80):
                end=min(start+80,len(y))
                item=chunk_dir/f"torch-{split}-{start:04}.npz"
                if not item.is_file():
                    vec,res,emb=[],[],[]
                    part_mem=torch.zeros(768,197*8)
                    for k in range(start,end,8):
                        images=torch.tensor(image[k:k+8])
                        a,h,e,all_tokens=cached_cls(v,images)
                        vec.append(a.numpy().copy());res.append(h.numpy().copy());emb.append(e.numpy().copy())
                        if split=="train":
                            # A chunk stores the sum of the unscaled [width, token*batch] matrices.
                            part_mem+=all_tokens.reshape(-1,a.shape[1]).T
                    save={"x":np.concatenate(vec),"res":np.concatenate(res),"embedding":np.concatenate(emb)}
                    if split=="train":
                        save["memory_sum"]=part_mem.numpy()
                    with item.with_suffix(".tmp").open("wb") as f:
                        np.savez(f,**save)
                    item.with_suffix(".tmp").replace(item)
                else:
                    reused[split]+=end-start
                blocks.append(item)
                print(f"{split} {end:4}/{len(y)} elapsed {time.perf_counter()-start_time:.2f}s",flush=True)
            for key in ("x","res","embedding"):
                a=[]
                for chunk in blocks:
                    with np.load(chunk) as z: a.append(z[key])
                data[key+"_"+split]=np.concatenate(a)
            if split=="train":
                for dom in (0,1):
                    mem=torch.zeros(768,197*8)
                    count=0
                    for k,chunk in enumerate(blocks):
                        start=k*80;end=min(start+80,len(y))
                        if task[start]!=dom:continue
                        assert np.all(task[start:end]==dom)
                        with np.load(chunk) as z:mem+=torch.from_numpy(z["memory_sum"])
                        count+=(end-start)*197
                    data[f"mem{dom}"]=(mem/count).numpy()
    np.savez_compressed(cache/"torch_fixture.npz",**data)
    metrics={"samples_sha256":fingerprint,"invocation_seconds":time.perf_counter()-start_time,"reused_images":reused,"encoded_train":len(data["y_train"]),"encoded_test":len(data["y_test"]),
             "class_prompts":len(tokens),"threads":args.threads,"torch":torch.__version__}
    (out/"torch_features.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(metrics,flush=True)

if __name__=="__main__":main()

