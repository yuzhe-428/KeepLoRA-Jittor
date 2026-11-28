"""Verify per-stage predictions, losses, and weights for both expanded conditions."""
import argparse
from pathlib import Path
import json
import numpy as np
from protocol import ROOT,BOUNDARIES,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",choices=("torch","torch-exact"),default="torch")
    args=parser.parse_args()
    reference=args.reference
    folder=ROOT/"data/expanded"
    result=ROOT/"results/expanded"
    manifest=json.loads((result/"samples.json").read_text(encoding="utf-8"))
    labels=np.asarray(manifest["splits"]["test"]["label"])
    domain=np.asarray(manifest["splits"]["test"]["domain"])
    checks={"reference":reference,"pixel_rows":len(labels),"conditions":{},"passed":True}
    limits={"grad":2e-4,"residual":2e-4,"init_delta":2e-4,"weight":3e-4,"losses":2e-3,"logits":.02}
    for policy in ("pretrained","history"):
        dirs=[folder/(b+"-"+policy) for b in (reference,"jittor")]
        outputs=[np.load(d/"evidence.npz") for d in dirs]
        runs=[json.loads((result/(b+"-"+policy)/"logs.json").read_text(encoding="utf-8")) for b in (reference,"jittor")]
        record={"protected_ranks":{b:r["protected_ranks"] for b,r in zip(("torch","jittor"),runs)},"measures":{},"stages":[]}
        passed=runs[0]["protected_ranks"]==runs[1]["protected_ranks"]
        for d in (0,1):
            for part,limit in limits.items():
                key=f"task{d}_{part}"
                a,b=[z[key] for z in outputs]
                err=float(np.max(np.abs(a-b)))
                ok=np.isfinite(err) and err<=limit and a.shape==b.shape
                record["measures"][key]={"max_abs":err,"limit":limit,"passed":bool(ok)}
                passed &= ok
        for stage in ("initial_logits","task0_logits","task1_logits","reloaded"):
            arrays=[z[stage] for z in outputs] if stage!="reloaded" else [np.load(d/"reloaded.npy") for d in dirs]
            pairs=[]
            for d,(lo,hi) in enumerate(zip(BOUNDARIES,BOUNDARIES[1:])):
                ix=domain==d
                preds=[x[ix,lo:hi].argmax(1)+lo for x in arrays]
                agree=int((preds[0]==preds[1]).sum())
                n=int(ix.sum())
                counts=[int((v==labels[ix]).sum()) for v in preds]
                pairs.append({"domain":d,"n":n,"agree":agree,"torch_correct":counts[0],"jittor_correct":counts[1]})
                passed &= agree==n
            record["stages"].append({"stage":stage,"domains":pairs})
        for d,z in zip(dirs,outputs):
            diff=float(np.max(np.abs(z["task1_logits"]-np.load(d/"reloaded.npy"))))
            record.setdefault("reloaded_max_abs",{})[d.name]=diff
            passed &= diff<=2e-4
        record["passed"]=bool(passed)
        checks["conditions"][policy]=record
        checks["passed"] &= bool(passed)
    feature_check={}
    with np.load(folder/"torch_fixture.npz") as ref,np.load(folder/"jittor_fixture.npz") as native:
        for key,limit in {"x_train":1e-4,"x_test":1e-4,"res_train":1e-4,"res_test":1e-4,
                          "embedding_test":1e-4,"text_features":1e-4,"mem0":1e-5,"mem1":1e-5}.items():
            a,b=ref[key],native[key]
            maximum=float(np.max(np.abs(a-b)))
            ok=a.shape==b.shape and np.isfinite(maximum) and maximum<=limit
            feature_check[key]={"max_abs":maximum,"limit":limit,"passed":bool(ok)}
            checks["passed"] &= bool(ok)
        for name in ("y","task"):
            for split in ("train","test"):
                key=f"{name}_{split}"
                ok=np.array_equal(ref[key],native[key])
                feature_check[key]={"identical":bool(ok)}
                checks["passed"] &= bool(ok)
    checks["frozen_features"]=feature_check
    controls={}
    for name in (reference,"jittor"):
        with np.load(folder/f"{name}-history/evidence.npz") as a,np.load(folder/f"{name}-pretrained/evidence.npz") as b:
            first=[float(np.max(np.abs(a[k]-b[k]))) for k in ("initial_logits","task0_losses","task0_logits","task0_weight")]
            controls[name]={"initial_scores_max_abs":first[0],"task0_losses_max_abs":first[1],
                            "task0_scores_max_abs":first[2],"task0_weights_max_abs":first[3]}
            checks["passed"] &= max(first)<=1.0e-4
    checks["first_task_same_protocol"]=controls

    write_json(result/("alignment.json" if reference=="torch" else "alignment-exact.json"),checks)
    print(json.dumps(checks),flush=True)
    if not checks["passed"]:
        raise SystemExit(1)

if __name__=="__main__":main()


