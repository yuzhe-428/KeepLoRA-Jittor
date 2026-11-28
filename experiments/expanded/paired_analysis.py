"""Compare the two old-task protection settings on the very same held-out images."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("initial_logits", "task0_logits", "task1_logits")
BRANCHES = ("pretrained", "history")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--from-runs", action="store_true",
                     help="Archive the independent outputs of the four completed training runs")
    cli.add_argument("--reference", choices=("torch","torch-exact"), default="torch",
                     help="PyTorch run to archive when rebuilding the portable score file")
    cli.add_argument("--output", type=Path, default=ROOT / "results/expanded")
    opts = cli.parse_args()
    official = ROOT / "results/expanded"
    opts.output.mkdir(parents=True,exist_ok=True)
    data = json.loads((official/"samples.json").read_text(encoding="utf8"))
    labels = np.array(data["splits"]["test"]["label"])
    domains = np.array(data["splits"]["test"]["domain"])
    source_ids = data["splits"]["test"]["row"]
    counts = np.bincount(labels)
    if len(counts)!=110 or np.any(counts!=counts[0]):
        raise ValueError("Expected 110 balanced classes")
    scorefile = official/"paired_scores.npz"
    if opts.from_runs:
        scores = {"reference_backend":np.asarray(opts.reference)}
        for fw in ("torch","jittor"):
            for branch in BRANCHES:
                name = fw+"-"+branch
                source_name = (opts.reference if fw=="torch" else fw) + "-" + branch
                raw_dir = ROOT/"data/expanded"/source_name
                with np.load(raw_dir/"evidence.npz",allow_pickle=False) as ev:
                    for key in (*STAGES, "task0_losses", "task1_losses"):
                        scores[name+"_"+key] = ev[key]
                scores[name+"_reload"] = np.load(raw_dir/"reloaded.npy",allow_pickle=False)
        np.savez_compressed(scorefile,**scores)
    with np.load(scorefile,allow_pickle=False) as archive:
        scores = {k:archive[k] for k in archive.files}
    preds, metrics, gaps = {}, {}, {}
    for fw in ("torch","jittor"):
        for branch in BRANCHES:
            name = fw+"-"+branch
            stages=[]
            for key in (*STAGES, "reload"):
                matrix = scores[name+"_"+key]
                if matrix.shape!=(len(labels),110) or not np.isfinite(matrix).all():
                    raise ValueError(f"Invalid score matrix: {name}/{key}")
                prediction = np.empty_like(labels)
                domain_stats=[]
                for d,(left,right) in enumerate(((0,100),(100,110))):
                    mask=domains==d
                    prediction[mask] = matrix[mask,left:right].argmax(1)+left
                    correct=int((prediction[mask]==labels[mask]).sum())
                    domain_stats.append(dict(correct=correct,n=int(mask.sum()),accuracy=correct/int(mask.sum())))
                preds[name+"_"+key]=prediction
                stages.append(domain_stats)
            assert np.array_equal(preds[name+"_task1_logits"],preds[name+"_reload"])
            m=domains==0
            old=preds[name+"_task0_logits"][m]==labels[m]
            final=preds[name+"_reload"][m]==labels[m]
            metrics[name]=dict(stages=stages,old_lost=int(np.sum(old & ~final)),
                               old_gained=int(np.sum(~old & final)),old_net_lost=int(old.sum()-final.sum()),
                               old_forgetting_pp=float(100*(old.mean()-final.mean())))
        names = [fw+"-"+v for v in BRANCHES]
        if not np.array_equal(preds[names[0]+"_task0_logits"],preds[names[1]+"_task0_logits"]):
            raise ValueError(f"{fw}: branches differ before historical protection can act")
        rows={}
        for d in (0,1):
            m=domains==d
            a=preds[names[0]+"_reload"][m]; b=preds[names[1]+"_reload"][m]; truth=labels[m]
            rescued=int(np.sum((a!=truth)&(b==truth)))
            harmed=int(np.sum((a==truth)&(b!=truth)))
            rows[str(d)]=dict(n=int(m.sum()),only_history_correct=rescued,only_pretrained_correct=harmed,
                              net_correct=rescued-harmed,pp=float(100*(rescued-harmed)/m.sum()),
                              predictions_changed=int(np.sum(a!=b)))
        gaps[fw]=rows
    align={}
    for branch in BRANCHES:
        rows={}
        for key in (*STAGES,"reload","task0_losses","task1_losses"):
            t=scores["torch-"+branch+"_"+key]; j=scores["jittor-"+branch+"_"+key]
            entry=dict(max_abs=float(np.max(np.abs(t-j))),shape=list(t.shape))
            if key in (*STAGES,"reload"):
                entry["agree"]=int(np.sum(preds["torch-"+branch+"_"+key]==preds["jittor-"+branch+"_"+key]))
            rows[key]=entry
        align[branch]=rows
    summary=dict(reference_backend=str(scores["reference_backend"].item()),stages=["initial","after_photos","after_digits","checkpoint_reload"],
                 by_run=metrics,history_vs_pretrained=gaps,between_frameworks=align)
    (opts.output/"paired_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf8")
    with (opts.output/"paired_predictions.csv").open("w",encoding="utf8",newline="") as stream:
        writer=csv.writer(stream)
        keys=[fw+"-"+v+"_"+stage for fw in ("torch","jittor") for v in BRANCHES for stage in ("task0_logits","reload")]
        writer.writerow(["dataset","source_row","truth"]+keys)
        for i,y in enumerate(labels):
            writer.writerow([("CIFAR-100","MNIST")[domains[i]],source_ids[i],data["classes"][y]]+
                            [data["classes"][preds[k][i]] for k in keys])
    print(json.dumps(gaps,indent=2))


if __name__=="__main__":
    main()

