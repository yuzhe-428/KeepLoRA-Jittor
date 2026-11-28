"""Draw the measured two-policy training trajectories and their inter-framework differences."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder=ROOT/"results/expanded"
    traces={}
    for fw in ("torch","jittor"):
        for branch in ("pretrained","history"):
            data=json.loads((folder/f"{fw}-{branch}"/"logs.json").read_text(encoding="utf8"))
            for domain in (0,1):
                rows=[r for r in data["steps"] if r["domain"]==domain]
                by_epoch=[np.mean([r["loss"] for r in rows if r["epoch"]==epoch])
                          for epoch in sorted({r["epoch"] for r in rows})]
                traces[fw,branch,domain]=(np.array([r["loss"] for r in rows]), np.array(by_epoch))
    fig,axs=plt.subplots(2,2,figsize=(10,5.6),layout="constrained",gridspec_kw={"height_ratios":[1.3,1]})
    names={"pretrained":"Pretrained directions only","history":"Pretrained + past task"}
    colors={"pretrained":"#56355f","history":"#12796c"}
    for d,title in enumerate(("CIFAR-100 · 100 classes","MNIST · 10 classes")):
        a,b=axs[:,d]
        for branch in ("pretrained","history"):
            ts,te=traces["torch",branch,d]; js,je=traces["jittor",branch,d]
            x=np.arange(1,len(te)+1)
            a.plot(x,te,color=colors[branch],ls="-" if branch=="pretrained" else "--",lw=2.6,
                   label=names[branch]+" / PyTorch")
            a.plot(x,je,color=colors[branch],ls="none",marker="o" if branch=="pretrained" else "x",
                   fillstyle="none",ms=7,label=names[branch]+" / Jittor")
            b.plot(np.arange(1,len(ts)+1),js-ts,color=colors[branch],
                   ls="-" if branch=="pretrained" else "--",lw=1.4)
        a.set(title=title,xlabel="Epoch",ylabel="Mean training cross-entropy",xticks=x)
        b.axhline(0,color="#777",linewidth=.6)
        b.set(xlabel="Optimization step",ylabel="Jittor − PyTorch loss")
        b.ticklabel_format(axis="y",style="sci",scilimits=(-2,2))
        for axis in (a,b):
            axis.spines[["top","right"]].set_visible(False)
            axis.grid(axis="y",alpha=.19)
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(folder/"training_curves.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()

