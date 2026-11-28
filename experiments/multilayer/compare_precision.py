"""Measure how changing numerical precision affects the same 440 held-out images."""
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]/"results/multilayer_full"

def main():
    primary=json.loads((ROOT/"primary.json").read_text(encoding="utf8"))
    samples=json.loads((ROOT/"samples.json").read_text(encoding="utf8"))["splits"]["test"]
    y=np.asarray(samples["labels"])
    d=np.asarray(samples["domain"])
    pairs=[
        ("pytorch_single_vs_primary","torch",primary["torch"]),
        ("pytorch_single_vs_jittor_primary","torch",primary["jittor"]),
        ("jittor_single_vs_primary","jittor",primary["jittor"]),
    ]
    result={}
    for tag,ref,target in pairs:
        with np.load(ROOT/ref/"eval.npz",allow_pickle=False) as a,np.load(ROOT/target/"eval.npz",allow_pickle=False) as b:
            stat={}
            for stage in ("initial_logits","task0_logits","task1_logits","reload"):
                if stage=="reload":
                    ra=np.load(ROOT/ref/"reload_logits.npy",allow_pickle=False)
                    rb=np.load(ROOT/target/"reload_logits.npy",allow_pickle=False)
                else:
                    ra,rb=a[stage],b[stage]
                rows=[]
                for domain,width,offset in ((0,100,0),(1,10,100)):
                    take=d==domain
                    left,right=ra[take,:width],rb[take,:width]
                    if not np.isfinite(left).all() or not np.isfinite(right).all():
                        raise ValueError((ref,target,stage,domain))
                    pa,pb=left.argmax(1)+offset,right.argmax(1)+offset
                    rows.append(dict(n=int(take.sum()),left_correct=int((pa==y[take]).sum()),
                                     right_correct=int((pb==y[take]).sum()),agree=int((pa==pb).sum()),
                                     max_abs=float(np.abs(left-right).max())))
                stat[stage]=rows
            stat["loss_differences"]=[float(np.abs(a[f"task{task}_losses"]-b[f"task{task}_losses"]).max()) for task in (0,1)]
            result[tag]=dict(left_run=ref,right_run=target,measurements=stat)
    (ROOT/"precision_comparison.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    for tag,record in result.items():
        print(tag, record["measurements"]["reload"])

if __name__=="__main__":
    main()
