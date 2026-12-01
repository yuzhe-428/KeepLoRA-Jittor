"""Compare independent PyTorch updates with an Aircraft Jittor run from common A/B0."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from train_stage import HERE, PREVIOUS, atomic_json, atomic_npz, load_tokens, preprocess, sha


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jittor", type=Path, default=HERE / "真实小样96层投影")
    p.add_argument("--out", type=Path, default=HERE / "真实小样双框架对齐")
    p.add_argument("--data", type=Path, default=HERE / "真实小样数据")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--project", type=Path, default=PREVIOUS)
    p.add_argument("--threads", type=int, default=2)
    return p.parse_args()


def chunks(arr, n):
    for i in range(0, len(arr), n):
        yield arr[i:i+n]


class TorchStage:
    def __init__(self, a, manifest, tokens):
        from torch_reference import Attention, KeepLoRA, model_api
        self.m = manifest
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        state = torch.jit.load(str(a.weights), map_location="cpu").state_dict()
        self.clip = model_api.build_model(state).float().eval().requires_grad_(False)
        del state
        self.mods = {}
        with np.load(a.jittor/"initial.npz", allow_pickle=False) as saved, torch.no_grad():
            for tower, backbone in (("v",self.clip.visual.transformer),("t",self.clip.transformer)):
                for i in range(manifest["first"],12):
                    block=backbone.resblocks[i]
                    attn=Attention(block.attn, tower=="t")
                    block.attn, block.attention = attn, attn.forward
                    for part in "qkvo":
                        k=f"{tower}.{i}.{part}"
                        proj=getattr(attn,part)
                        adapter=KeepLoRA(proj.weight.shape[1],proj.weight.shape[0],manifest["rank"],1,dtype=torch.float32)
                        adapter.lora_A.copy_(torch.from_numpy(saved[k+".A"]))
                        adapter.lora_B.copy_(torch.from_numpy(saved[k+".B0"]))
                        proj.weight.sub_(adapter.get_delta_weight())
                        proj.adapter=adapter
                        proj.active=True
                        self.mods[k]=proj

    def encode_text_chunk(self, inds):
        tok = self.tokens[inds]
        end=tok.argmax(dim=1)
        length=end.max().item()+1
        x=self.clip.token_embedding(tok[:,:length])+self.clip.positional_embedding[:length]
        x=self.clip.transformer(x.transpose(0,1)).transpose(0,1)
        x=self.clip.ln_final(x)[torch.arange(len(tok)),end] @ self.clip.text_projection
        return F.normalize(x,dim=-1)

    def text_groups(self):
        return chunks(np.arange(len(self.tokens)),self.m["text_chunk"])

    def evaluate(self, images):
        with torch.no_grad():
            text=torch.cat([self.encode_text_chunk(g) for g in self.text_groups()])
            return torch.cat([(self.clip.logit_scale.exp()*F.normalize(self.clip.encode_image(ix),dim=-1)) @ text.T
                              for ix in images.split(self.m["micro"])]).numpy()

    def backward(self, images, labels, order):
        with torch.no_grad():
            embeds=torch.cat([self.encode_text_chunk(g) for g in self.text_groups()])
        embeds.requires_grad_()
        loss_value=0.
        for ix in chunks(order,self.m["micro"]):
            vision=F.normalize(self.clip.encode_image(images[ix]),dim=-1)
            logits=(self.clip.logit_scale.exp()*vision) @ embeds.T
            loss=F.cross_entropy(logits,labels[ix])*(len(ix)/len(order))
            loss.backward()
            loss_value += loss.item()
        for g in self.text_groups():
            self.encode_text_chunk(g).backward(embeds.grad[g])
        return loss_value


def main():
    a=arguments()
    sys.path.insert(0,str(a.project/"experiments"/"multilayer"))
    m=json.loads((a.jittor/"manifest.json").read_text(encoding="utf-8"))
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(m["seed"])
    weights_digest=sha(a.weights)
    if weights_digest != "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f":
        raise ValueError("Expected OpenAI CLIP ViT-B/16 checkpoint")
    names=(a.data/"variants.txt").read_text(encoding="utf-8").splitlines()
    ids,prompts=load_tokens(a.project,names)
    if prompts!=m["prompts"] or hashlib.sha256(ids.tobytes()).hexdigest()!=m["token_sha256"]:
        raise ValueError("Jittor and PyTorch prompt or token order differs")
    pixels={}
    image_digests={}
    for split in ("train","test"):
        src=m["image_ids_"+split]
        mat=np.stack([preprocess(a.data/"images"/(i+".jpg")) for i in src])
        image_digests[split]=hashlib.sha256(mat.tobytes()).hexdigest()
        pixels[split]=torch.from_numpy(mat)
    labels=torch.tensor(m["train_targets"],dtype=torch.long)
    a.out.mkdir(parents=True,exist_ok=True)
    engine=TorchStage(a,m,ids)
    optimizer=torch.optim.AdamW([p.adapter.lora_B for p in engine.mods.values()],lr=.001,weight_decay=.01)
    total=m["steps_per_epoch"]*m["epochs"]
    scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.001,total_steps=total)
    losses=[]
    with np.load(a.jittor/"order.npz",allow_pickle=False) as orders:
        for ep in range(m["epochs"]):
            for order in chunks(orders[f"epoch_{ep+1}"],m["batch"]):
                optimizer.zero_grad(set_to_none=True)
                loss=engine.backward(pixels["train"],labels,order)
                lr=optimizer.param_groups[0]["lr"]
                optimizer.step()
                scheduler.step()
                losses.append(float(loss))
                print(f"Epoch {ep+1} step {len(losses)} loss={loss:.9f} lr={lr:.10g}",flush=True)
    logits=engine.evaluate(pixels["test"])
    tf={k:v.adapter.lora_B.detach().numpy() for k,v in engine.mods.items()}
    atomic_npz(a.out/"pytorch.npz", {"loss":np.array(losses),"logits":logits,**tf})
    with np.load(a.jittor/"training.npz",allow_pickle=False) as trained, np.load(a.jittor/"initial.npz",allow_pickle=False) as first:
        jl=trained["losses"]
        rows={}
        squared_error=0.
        squared_update=0.
        for k,b in tf.items():
            native=trained[k+".B"].astype(np.float64)
            initial=first[k+".B0"].astype(np.float64)
            diff=b.astype(np.float64)-native
            update=native-initial
            squared_error += float((diff*diff).sum())
            squared_update += float((update*update).sum())
            rows[k]=dict(max_abs=float(abs(diff).max()),l2_error=float(np.linalg.norm(diff)),
                         jittor_update_l2=float(np.linalg.norm(update)),torch_update_l2=float(np.linalg.norm(b-initial)))
    with np.load(a.jittor/"live_logits.npz",allow_pickle=False) as scores:
        target=scores["scores"];sub=logits[scores["rows"]]
    delta=np.abs(target-sub); pred=logits.argmax(1)
    with np.load(a.jittor/"test_predictions.npz",allow_pickle=False) as d:
        jp=d["predictions"];y=d["targets"]
    def classes(pred):
        return [names[int(i)] for i in pred]
    report=dict(protocol="controlled two independent optimizer runs from matched per-projection A and B0",
                weights_sha256=weights_digest,initial_sha256=sha(a.jittor/"initial.npz"),source_order_sha256=sha(a.jittor/"order.npz"),
                tokens_sha256=m["token_sha256"],pixel_sha256=image_digests,
                frameworks=dict(torch=torch.__version__,jittor_training="float32"),dtype="float32",
                train_images=len(labels),test_images=len(y),classes=len(names),projections=len(rows),steps=len(losses),
                torch_losses=losses,jittor_losses=jl.tolist(),loss_max_abs=float(abs(np.array(losses)-jl).max()),
                b_max_abs=max(v["max_abs"] for v in rows.values()),b_global_relative_update_l2=float((squared_error/squared_update)**.5),
                logits_compared=int(delta.size),logit_max_abs=float(delta.max()),logit_mean_abs=float(delta.mean()),
                top1_agreement=int((jp==pred).sum()),jittor_correct=int((jp==y).sum()),torch_correct=int((pred==y).sum()),
                test_labels=classes(y),torch_predictions=classes(pred),jittor_predictions=classes(jp),B=rows)
    atomic_json(a.out/"alignment.json",report)
    if not np.isfinite([report[k] for k in ("loss_max_abs","b_max_abs","logit_max_abs","b_global_relative_update_l2")]).all():
        raise FloatingPointError("Nonfinite comparison")
    print({k:report[k] for k in ("steps","torch_losses","loss_max_abs","b_max_abs","b_global_relative_update_l2","logit_max_abs","logit_mean_abs","top1_agreement","torch_correct")},flush=True)


if __name__=="__main__":
    main()

