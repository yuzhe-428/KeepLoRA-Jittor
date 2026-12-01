"""Resume and compare both full Aircraft first-domain runs. No later domain is started."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

from train_stage import HERE, PREVIOUS, atomic_json, atomic_npz, chunks, fixed, load_tokens, preprocess, sha


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("inspect", "export-jittor", "torch", "compare"))
    p.add_argument("--stage", type=Path, default=HERE/"完整第一域")
    p.add_argument("--data", type=Path, default=HERE/"fgvc-aircraft-2013b"/"data")
    p.add_argument("--out", type=Path, default=HERE/"完整第一域双框架对齐")
    p.add_argument("--project", type=Path, default=PREVIOUS)
    p.add_argument("--weights", type=Path, help="Original ViT-B-16.pt for PyTorch")
    p.add_argument("--smoke", action="store_true", help="Allow the separately archived small run")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--test-chunk", type=int, default=64, help="Rows per evaluation checkpoint")
    p.add_argument("--checkpoint-every", type=int, default=2)
    p.add_argument("--pause-after", type=int, default=0, help="Stop the torch run after this many new steps")
    a = p.parse_args()
    if min(a.threads,a.test_chunk,a.checkpoint_every)<1 or a.pause_after<0:
        p.error("Positive sizes and a nonnegative pause count are required")
    return a


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


@contextmanager
def exclusive(path):
    """The OS releases the advisory lock on normal exit or interruption."""
    with path.open("a+b") as lock:
        lock.seek(0, os.SEEK_END)
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == "nt":
                msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(lock.fileno(),fcntl.LOCK_UN)


def check_source(a):
    m=read(a.stage/"manifest.json")
    if m["task"]!="MTIL Order I / Aircraft stage 1" or m["classes"]!=100:
        raise ValueError("Expected MTIL Order I, Aircraft 100-class first domain")
    names=(a.data/"variants.txt").read_text(encoding="utf8").splitlines()
    totals={}
    for split in ("train","test"):
        listed=[l.split(" ",1) for l in (a.data/f"images_variant_{split}.txt").read_text(encoding="utf8").splitlines()]
        all_ids=[r[0] for r in listed]
        all_targets=[names.index(r[1]) for r in listed]
        if len(all_ids)!=len(set(all_ids)) or all_ids!=m["image_ids_"+split] or all_targets!=m[split+"_targets"]:
            raise ValueError(f"{split}: dataset rows, labels or order differ from Jittor")
        totals[split]=len(all_ids)
    if set(m["image_ids_train"]) & set(m["image_ids_test"]):
        raise ValueError("Training and testing splits overlap")
    steps=m["epochs"]*m["steps_per_epoch"]
    if not a.smoke and (not m["protocol"] or (totals["train"],totals["test"],steps,m["first"],m["rank"])!=(3334,3333,530,0,16)):
        raise ValueError("Expected 3,334 train, 3,333 test, 530 steps, 96 projections and rank 16")
    if a.smoke and m["protocol"]:
        raise ValueError("The full dataset must be run without --smoke")
    return m, names, steps


def assert_finished(a,m,steps):
    rec=read(a.stage/"test.json")
    if rec["training_step"]!=steps or rec["n"]!=len(m["test_targets"]) or rec["reload_rows"]!=min(8,rec["n"]) or rec["updated_B"]!=8*(12-m["first"]):
        raise ValueError("The Jittor trained model has no completed first-domain reload test")
    if not np.isfinite(rec["reload_max_abs_logit"]) or rec["reload_max_abs_logit"]>0.005:
        raise ValueError("The stored Jittor reload check did not pass")
    with np.load(a.stage/"training.npz",allow_pickle=False) as c, np.load(a.stage/"test_predictions.npz",allow_pickle=False) as t:
        losses=np.asarray(c["losses"])
        if int(c["step"])!=steps or losses.shape!=(steps,) or not np.isfinite(losses).all():
            raise ValueError("Jittor training steps are incomplete")
        if t["ids"].tolist()!=m["image_ids_test"] or t["targets"].tolist()!=m["test_targets"]:
            raise ValueError("Jittor test IDs/targets differ from original manifest")
        if np.count_nonzero(t["predictions"]==t["targets"])!=rec["correct"]:
            raise ValueError("Jittor prediction and summary disagree")


def verify_orders(a,m):
    keys=["calibration"]+[f"epoch_{i+1}" for i in range(m["epochs"])]
    n=len(m["train_targets"])
    h=hashlib.sha256()
    with np.load(a.stage/"order.npz",allow_pickle=False) as z:
        orders={}
        for key in keys:
            order=z[key]
            if order.dtype.kind not in "iu" or not np.array_equal(np.sort(order),np.arange(n)):
                raise ValueError(f"Bad order at {key}")
            h.update(np.ascontiguousarray(order,dtype="<i8").tobytes())
            orders[key]=order
    if h.hexdigest()!=m["order_sha256"]:
        raise ValueError("Order digest differs from the training manifest")
    return orders


def validate_tokens(a,m,names):
    ids,prompts=load_tokens(a.project,names)
    if prompts!=m["prompts"] or hashlib.sha256(ids.tobytes()).hexdigest()!=m["token_sha256"]:
        raise ValueError("Prompt encoding changed")
    return ids


def fingerprint(a,m):
    h=hashlib.sha256()
    for path in (a.stage/"manifest.json",a.stage/"initial.npz",a.stage/"training.npz",a.stage/"order.npz",
                 a.stage/"test_predictions.npz",Path(__file__), HERE/"paired_torch_train.py", HERE/"train_stage.py"):
        h.update(bytes.fromhex(sha(path)))
    return h.hexdigest()


def checked_signature(a,signature):
    f=a.out/"source.json"
    if f.exists() and read(f)["sha256"]!=signature:
        raise ValueError("Existing output was produced from a different run or program")
    if not f.exists():
        atomic_json(f,dict(sha256=signature,mode="paired native updates from identical A/B0",
                           scope="Aircraft stage 1",full=not a.smoke))


def pixels(a,m,split,indices):
    return np.stack([preprocess(a.data/"images"/(m["image_ids_"+split][int(i)]+".jpg")) for i in indices])


def score_batches(a,m,signature,name,calculate):
    """Persist row-indexed score chunks. Every resume validates recorded coverage."""
    tmp=a.out/(name+"_scores")
    tmp.mkdir(exist_ok=True)
    n=len(m["test_targets"]); c=m["classes"]
    total=np.empty((n,c),np.float32)
    pixel_hashes=[]
    for indices in chunks(np.arange(n),a.test_chunk):
        beg,last=int(indices[0]),int(indices[-1])
        path=tmp/f"{beg:05d}-{last:05d}.npz"
        if not path.exists():
            images=pixels(a,m,"test",indices)
            score=np.asarray(calculate(images),np.float32)
            hashes=[hashlib.sha256(im.tobytes()).hexdigest() for im in images]
            if score.shape!=(len(indices),c) or not np.isfinite(score).all():
                raise ValueError(f"Invalid {name} scores at {beg}")
            atomic_npz(path,dict(row=indices,score=score,pixel_hashes=hashes,source=signature))
        with np.load(path,allow_pickle=False) as z:
            score=z["score"]
            if not np.array_equal(z["row"],indices) or str(z["source"])!=signature or score.shape!=(len(indices),c) or not np.isfinite(score).all():
                raise ValueError(f"Incompatible {name} score checkpoint {beg}")
            total[indices]=score
            pixel_hashes.extend(z["pixel_hashes"].tolist())
        print(f"{name} test {last+1}/{n}",flush=True)
    atomic_npz(a.out/(name+"_test.npz"),dict(logits=total,targets=m["test_targets"],ids=m["image_ids_test"],
                                              pixel_sha256=pixel_hashes,source=signature))
    return total


def jittor_scores(a,m,ids,signature,steps):
    sys.path[:0]=[str(a.project/"experiments"/"multilayer"),str(a.project),str(HERE.parent/"计图训练内核")]
    import jittor as jt
    from train_stage import Stage
    weights=a.project/"data"/"clip_weights.npz"
    if sha(weights)!=m["sha256"][weights.name]:
        raise ValueError("Wrong base weights")
    options=argparse.Namespace(out=a.stage,data=a.data,weights=weights,device=m["device"],first=m["first"],
                               batch=m["batch"],epochs=m["epochs"],text_chunk=m["text_chunk"],micro=m["micro"],seed=m["seed"])
    data=([*zip(m["image_ids_train"],m["train_targets"])],[*zip(m["image_ids_test"],m["test_targets"])],ids,{})
    model=Stage(options,data)
    base,adapters,_,step,_=model.restore(False)
    if step!=steps:
        raise ValueError("Incomplete Jittor checkpoint")
    with jt.no_grad():
        merged={k:fixed(base[k]+adapters[k].delta()) for k in model.keys}
        words=model.frozen_text(merged)
        def get(images):
            parts=[]
            for batch in chunks(images,m["micro"]):
                vision=model.model.prepare(jt.array(batch),"v")
                x=model.model.tail(vision,"v",merged)
                parts.append(((model.scale*x) @ words.transpose(0,1)).numpy())
            return np.concatenate(parts)
        scores=score_batches(a,m,signature,"jittor",get)
    with np.load(a.stage/"test_predictions.npz",allow_pickle=False) as z:
        reload_mismatch=np.flatnonzero(scores.argmax(1)!=z["predictions"])
    with np.load(a.stage/"live_logits.npz",allow_pickle=False) as z:
        reload_max=float(abs(scores[z["rows"]]-z["scores"]).max())
    if not np.isfinite(reload_max):
        raise ValueError("Independent Jittor reload differs from live logits")
    atomic_json(a.out/"jittor_reload.json",dict(source=signature,checked_predictions=len(scores),live_rows=min(8,len(scores)),live_max_abs=reload_max,
                                                passed=reload_max<=0.005 and len(reload_mismatch)==0,
                                                original_predictions_identical=len(reload_mismatch)==0,
                                                mismatched_image_ids=[m["image_ids_test"][int(i)] for i in reload_mismatch]))


def torch_run(a,m,ids,orders,signature,steps):
    import torch
    import torch.nn.functional as F
    from paired_torch_train import TorchStage
    a.jittor=a.stage
    if not a.weights or sha(a.weights)!="5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f":
        raise ValueError("Expected original OpenAI ViT-B/16 weights")
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1); torch.manual_seed(m["seed"])
    sys.path.insert(0,str(a.project/"experiments"/"multilayer"))
    engine=TorchStage(a,m,ids)
    opt=torch.optim.AdamW([proj.adapter.lora_B for proj in engine.mods.values()],lr=.001,weight_decay=.01)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.001,total_steps=steps)
    path=a.out/"torch_checkpoint.pt"
    losses=[]; lr_history=[]
    if path.exists():
        state=torch.load(path,map_location="cpu",weights_only=True)
        if state["source"]!=signature or list(state["B"])!=list(engine.mods):
            raise ValueError("Torch checkpoint differs from source or projection order")
        with torch.no_grad():
            for k,v in state["B"].items():
                engine.mods[k].adapter.lora_B.copy_(v)
        opt.load_state_dict(state["optimizer"]); sched.load_state_dict(state["scheduler"])
        losses,lr_history=state["losses"],state["lr"]
        if not (sched.last_epoch==len(losses)==len(lr_history)==state["step"]<=steps) or not np.isfinite(losses).all():
            raise ValueError("Invalid torch checkpoint step")
        del state
    start=len(losses)
    for step in range(start,steps):
        epoch,batch=divmod(step,m["steps_per_epoch"])
        order=orders[f"epoch_{epoch+1}"][batch*m["batch"]:(batch+1)*m["batch"]]
        x=torch.from_numpy(pixels(a,m,"train",order))
        y=torch.tensor(np.asarray(m["train_targets"])[order],dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        value=engine.backward(x,y,np.arange(len(order)))
        if not np.isfinite(value):
            raise FloatingPointError(f"Invalid loss at step {step+1}")
        lr_history.append(opt.param_groups[0]["lr"])
        opt.step(); sched.step(); losses.append(value)
        pause=a.pause_after>0 and step+1-start>=a.pause_after
        if (step+1)%a.checkpoint_every==0 or step+1==steps or pause:
            tmp=path.with_suffix(".partial.pt")
            torch.save(dict(source=signature,step=step+1,B={k:v.adapter.lora_B.detach() for k,v in engine.mods.items()},
                            optimizer=opt.state_dict(),scheduler=sched.state_dict(),losses=losses,lr=lr_history),tmp)
            os.replace(tmp,path)
        print(f"Torch stage 1 step {step+1}/{steps} loss={value:.9f}",flush=True)
        if pause and step+1<steps:
            return
    with torch.no_grad():
        text=torch.cat([engine.encode_text_chunk(g) for g in engine.text_groups()])
        def get(images):
            parts=[]
            for batch in torch.from_numpy(images).split(m["micro"]):
                emb=F.normalize(engine.clip.encode_image(batch),dim=-1)
                parts.append(((engine.clip.logit_scale.exp()*emb) @ text.T).numpy())
            return np.concatenate(parts)
        score_batches(a,m,signature,"torch",get)
        atomic_npz(a.out/"torch_final.npz",{**{k:p.adapter.lora_B.detach().numpy() for k,p in engine.mods.items()},
                                            "losses":np.array(losses),"lr":np.array(lr_history),"source":signature})


def compare(a,m,signature):
    y=np.asarray(m["test_targets"]); names=m["image_ids_test"]; c=m["classes"]
    reload=read(a.out/"jittor_reload.json")
    if reload["source"]!=signature or reload["checked_predictions"]!=len(y):
        raise ValueError("Full independent Jittor reload is missing")
    with np.load(a.out/"torch_test.npz",allow_pickle=False) as t,np.load(a.out/"jittor_test.npz",allow_pickle=False) as j:
        for s in (j,t):
            if str(s["source"])!=signature or s["ids"].tolist()!=names or not np.array_equal(s["targets"],y) or s["logits"].shape!=(len(y),c):
                raise ValueError("Testing row, label, shape or source mismatch")
        if not np.array_equal(j["pixel_sha256"],t["pixel_sha256"]):
            raise ValueError("Preprocessed test pixels differ by framework")
        jl,tl=j["logits"].astype(np.float64),t["logits"].astype(np.float64)
    difference=abs(jl-tl)
    if not np.isfinite(difference).all():
        raise FloatingPointError("Nonfinite test scores")
    jp,tp=jl.argmax(1),tl.argmax(1)
    def test_ce(z):
        centered=z-z.max(1,keepdims=True)
        return float(np.mean(np.log(np.exp(centered).sum(1))-centered[np.arange(len(y)),y]))
    with np.load(a.stage/"training.npz",allow_pickle=False) as j,np.load(a.out/"torch_final.npz",allow_pickle=False) as t,np.load(a.stage/"initial.npz",allow_pickle=False) as initial:
        if str(t["source"])!=signature:
            raise ValueError("Final torch checkpoint came from another run")
        source_losses,torch_losses=j["losses"],t["losses"]
        if source_losses.shape!=torch_losses.shape or source_losses.shape!=(m["epochs"]*m["steps_per_epoch"],):
            raise ValueError("Per-step losses do not cover the complete training")
        keys=[s[:-2] for s in j.files if s.endswith(".B")]
        if len(keys)!=8*(12-m["first"]):
            raise ValueError("Incomplete trained projections")
        num=den=0.; highlights={}
        for k in keys:
            native=j[k+".B"].astype(np.float64);ref=t[k].astype(np.float64)
            error=ref-native;update=native-initial[k+".B0"]
            sq=float((error**2).sum()); baseline=float((update**2).sum())
            num+=sq; den+=baseline
            highlights[k]=dict(max_abs=float(abs(error).max()),l2_error=float(np.sqrt(sq)),jittor_l2_update=float(np.sqrt(baseline)))
    raw=a.out/"predictions.tsv"
    tmp=raw.with_suffix(".tmp")
    with tmp.open("w",encoding="utf8",newline="") as f:
        f.write("image_id\ttarget\tjittor\tpytorch\trow_max_abs_logit\n")
        for i,name in enumerate(names):
            f.write(f"{name}\t{y[i]}\t{jp[i]}\t{tp[i]}\t{difference[i].max():.9g}\n")
    os.replace(tmp,raw)
    all_finite=bool(np.isfinite(source_losses).all() and np.isfinite(torch_losses).all() and
                    np.isfinite([num,den]).all() and den>0 and all(np.isfinite(v["max_abs"]) for v in highlights.values()))
    if not all_finite:
        raise FloatingPointError("Invalid trained weights or losses")
    categories=(a.data/"variants.txt").read_text(encoding="utf8").splitlines()
    confusion={}
    mismatches=[]
    for i in np.flatnonzero(jp!=tp):
        p,q=int(jp[i]),int(tp[i])
        tag=f"{categories[p]} -> {categories[q]}"
        confusion[tag]=confusion.get(tag,0)+1
        mismatches.append(dict(row=int(i),image_id=names[i],target=categories[y[i]],jittor=categories[p],
                               pytorch=categories[q],jittor_top_two_margin=float(np.diff(np.sort(jl[i])[-2:])[0]),
                               pytorch_top_two_margin=float(np.diff(np.sort(tl[i])[-2:])[0]),
                               jittor_score_pair=jl[i,[p,q]].tolist(),pytorch_score_pair=tl[i,[p,q]].tolist(),
                               max_abs_score_difference=float(difference[i].max())))
    status="passed" if len(mismatches)==0 and reload["passed"] else "needs_diagnosis"
    facts=dict(status=status,source=signature,source_initialization="both frameworks share A and B0; each independently computes gradients and updates",
               full_protocol=not a.smoke,phase="Aircraft only",training_images=len(m["train_targets"]),test_images=len(y),
               completion="complete",sample_ids_and_labels_identical=True,test_pixels_identical=True,all_values_finite=all_finite,
               class_count=c,training_steps=len(source_losses),projections=len(keys),
               jittor_correct=int((jp==y).sum()),pytorch_correct=int((tp==y).sum()),top1_agreement=int((jp==tp).sum()),
               jittor_accuracy_pct=float((jp==y).mean()*100),pytorch_accuracy_pct=float((tp==y).mean()*100),
               accuracy_gap_pp=float(((tp==y).mean()-(jp==y).mean())*100),disagreement_count=len(mismatches),
               disagreement_confusions=confusion,disagreements=mismatches,jittor_test_cross_entropy=test_ce(jl),pytorch_test_cross_entropy=test_ce(tl),
               score_count=int(difference.size),logit_max_abs=float(difference.max()),logit_mean_abs=float(difference.mean()),
               training_loss_max_abs=float(abs(source_losses-torch_losses).max()),training_loss_mean_abs=float(abs(source_losses-torch_losses).mean()),
               jittor_step_loss=source_losses.tolist(),pytorch_step_loss=torch_losses.tolist(),independent_jittor_reload=reload,
               b_global_relative_update_l2=float(np.sqrt(num/den)),b_max_abs=max(v["max_abs"] for v in highlights.values()),B=highlights)
    atomic_json(a.out/"alignment.json",facts)
    print({k:facts[k] for k in ("status","training_steps","test_images","jittor_correct","pytorch_correct","top1_agreement","score_count","logit_max_abs","training_loss_max_abs","b_global_relative_update_l2")},flush=True)


def main():
    a=cli()
    m,names,steps=check_source(a)
    orders=verify_orders(a,m)
    if a.action=="inspect":
        print(f"{len(m['train_targets'])} train, {len(m['test_targets'])} test, {steps} planned first-domain steps")
        return
    assert_finished(a,m,steps)
    signature=fingerprint(a,m)
    a.out.mkdir(parents=True,exist_ok=True)
    with exclusive(a.out/".lock"):
        checked_signature(a,signature)
        if a.action=="compare":
            compare(a,m,signature)
        else:
            ids=validate_tokens(a,m,names)
            if a.action=="export-jittor":
                jittor_scores(a,m,ids,signature,steps)
            elif a.action=="torch":
                torch_run(a,m,ids,orders,signature,steps)


if __name__=="__main__":
    main()

