"""Compare actual dual-encoder training traces, adapter coverage and reloaded predictions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("initial_logits", "task0_logits", "task1_logits", "reload")
LOGIT_LIMIT = 0.005
LOSS_LIMIT = 0.0005


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def matrices(log):
    count = log["task_stats"]
    return [row.get("update_norm", {name:fields["merged_update_norm"] for name,fields in
                                    row.get("projection_stats",{}).items()}) for row in count]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=ROOT/"results/multilayer")
    cli.add_argument("--samples", type=Path)
    cli.add_argument("--torch-dir", type=Path, help="Directory of the PyTorch run")
    cli.add_argument("--jittor-dir", type=Path, help="Directory of the Jittor run")
    cli.add_argument("--output", type=Path)
    opts = cli.parse_args()
    dest = opts.output or opts.runs
    metadata_path = opts.runs/"primary.json"
    setup = read(metadata_path) if metadata_path.exists() else {"torch":"torch","jittor":"jittor"}
    manifest = read(opts.samples or opts.runs/"samples.json")
    sample = manifest["splits"]["test"]
    labels = np.array(sample["labels"])
    domains = np.array(sample["domain"])
    ground_ids = np.array(sample["source_row"])
    if len(labels)!=len(set(zip(domains,ground_ids))):
        raise ValueError("Duplicated held-out source rows")
    widths=[len(np.unique(labels[domains==d])) for d in (0,1)]
    offsets=[0,widths[0]]
    fr_logs, traces, norms = {}, {}, {}
    for fw in ("torch","jittor"):
        selected = opts.torch_dir if fw=="torch" else opts.jittor_dir
        run=selected or opts.runs/setup[fw]
        fr_logs[fw]=read(run/"logs.json")
        with np.load(run/"eval.npz",allow_pickle=False) as ev:
            traces[fw] = {k:ev[k] for k in ev.files}
        traces[fw]["reload"]=np.load(run/"reload_logits.npy",allow_pickle=False)
        norms[fw]=matrices(fr_logs[fw])
    coverage = []
    expected={f"{tower}.{i}.{k}" for tower in ("vis","txt") for i in range(12) for k in "qkvo"}
    valid = True
    for task in (0,1):
        for fw, cols in norms.items():
            if set(cols[task])!=expected:
                raise ValueError(f"{fw} task {task} missing {expected-set(cols[task])}")
            updated = [k for k,val in cols[task].items() if np.isfinite(val) and val>0]
            coverage.append(dict(framework=fw,domain=task,projections=len(expected),updated=len(updated),
                                 smallest=float(min(cols[task].values())),largest=float(max(cols[task].values()))))
            valid &= len(updated)==len(expected)
    stages = {}
    pred={}
    for stage in STAGES:
        by_domain = []
        for d in (0,1):
            mask=domains==d
            target=labels[mask]-offsets[d]
            a=traces["torch"][stage][mask]
            b=traces["jittor"][stage][mask]
            if a.shape != b.shape:
                raise ValueError((stage,d,a.shape,b.shape))
            active=slice(offsets[d],offsets[d]+widths[d]) if a.shape[1]==sum(widths) else slice(0,widths[d])
            a,b=a[:,active],b[:,active]
            if a.shape[1]!=widths[d] or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError("Invalid active-domain logits")
            pa,pb=a.argmax(1),b.argmax(1)
            max_abs=float(np.max(np.abs(a-b)))
            agree=int(np.sum(pa==pb))
            by_domain.append(dict(n=len(target),torch_correct=int(np.sum(pa==target)),jittor_correct=int(np.sum(pb==target)),
                                  agree=agree,max_abs=max_abs))
            valid &= agree==len(target) and max_abs<=LOGIT_LIMIT
            for fw,pp in (("torch",pa),("jittor",pb)):
                pred[fw,stage,d]=pp+offsets[d]
        stages[stage]=by_domain
    loss = []
    for task in (0,1):
        k=f"task{task}_losses"
        x=traces["torch"][k]; y=traces["jittor"][k]
        if x.shape!=y.shape or not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(k)
        gap=float(np.abs(x-y).max())
        loss.append(dict(task=task,steps=len(x),max_abs=gap))
        valid &= gap<=LOSS_LIMIT
    ranks=[]
    for t in (0,1):
        a=fr_logs["torch"]["task_stats"][t]; b=fr_logs["jittor"]["task_stats"][t]
        for key in ("rank_before","rank_after"):
            diffs=[abs(a[key][k]-b[key][k]) for k in expected]
            ranks.append(dict(task=t,stage=key,equal=sum(i==0 for i in diffs),total=len(diffs),max_difference=max(diffs)))
            valid &= max(diffs)==0
    reload_errors={}
    for fw in traces:
        max_abs=0
        for d in (0,1):
            m=domains==d
            score=traces[fw]["task1_logits"][m]; copy=traces[fw]["reload"][m]
            cols=slice(offsets[d],offsets[d]+widths[d]) if score.shape[1]==sum(widths) else slice(0,widths[d])
            max_abs=max(max_abs,float(np.abs(score[:,cols]-copy[:,cols]).max()))
            valid &= np.array_equal(pred[fw,"task1_logits",d],pred[fw,"reload",d])
        reload_errors[fw]=max_abs
        valid &= max_abs<=.001
    dest.mkdir(parents=True,exist_ok=True)
    transitions = {}
    for fw in ("torch","jittor"):
        transitions[fw] = {}
        for previous,current in (("initial_logits","task0_logits"),("task0_logits","task1_logits")):
            rows = []
            for d in (0,1):
                before = pred[fw,previous,d]
                after = pred[fw,current,d]
                truth = labels[domains==d]
                was = before==truth
                now = after==truth
                rows.append(dict(n=len(truth),kept_correct=int(np.sum(was&now)),
                                 corrected=int(np.sum(~was&now)),lost=int(np.sum(was&~now)),
                                 wrong_to_different_wrong=int(np.sum(~was&~now&(before!=after)))))
            transitions[fw][current] = rows
    report=dict(passed=bool(valid),logit_tolerance=LOGIT_LIMIT,loss_tolerance=LOSS_LIMIT,
                dataset_widths=widths,stages=stages,coverage=coverage,losses=loss,subspace_ranks=ranks,
                reload_max_abs=reload_errors,transitions=transitions)
    (dest/"alignment.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    with (dest/"predictions.csv").open("w",encoding="utf8",newline="") as handle:
        out=csv.writer(handle)
        out.writerow(["dataset","source_test_row","label","torch_prediction","jittor_prediction"])
        for d in (0,1):
            for i,src,y,t,j in zip(np.flatnonzero(domains==d),ground_ids[domains==d],labels[domains==d],
                                   pred["torch","reload",d],pred["jittor","reload",d]):
                out.writerow([("CIFAR-100","MNIST")[d],int(src),int(y),int(t),int(j)])
    print(json.dumps(report,indent=2))
    return 0 if valid else 1


if __name__=="__main__":
    raise SystemExit(main())

