"""Shared task boundaries and reporting for the expanded four-condition experiment."""
import argparse
import json
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BOUNDARIES=(0,100,110)


def cli(backend):
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("train","test"))
    p.add_argument("--policy",choices=("pretrained","history"),required=True)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--rank",type=int,default=16)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--checkpoint",type=Path,help="Weight archive for independent testing")
    p.add_argument("--fixture",type=Path,help="Frozen features computed by this backend")
    p.add_argument("--test-output",type=Path,help="Alternative directory for independent testing outputs")
    if backend=="torch":
        p.add_argument("--svd",choices=("upstream","exact"),default="upstream",
                       help="v1 randomized low rank, or exact thin SVD for a matched-algorithm control")
    args=p.parse_args()
    method="torch-exact" if getattr(args,"svd",None)=="exact" else backend
    if args.fixture is None:
        args.fixture=ROOT/f"data/expanded/{backend}_fixture.npz"
    args.store=ROOT/f"data/expanded/{method}-{args.policy}"
    args.logs=ROOT/f"results/expanded/{method}-{args.policy}"
    if args.mode=="test" and args.test_output is not None:
        args.test_output.mkdir(parents=True,exist_ok=True)
    else:
        args.store.mkdir(parents=True,exist_ok=True)
        args.logs.mkdir(parents=True,exist_ok=True)
    return args


def write_json(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")


def metrics(scores,labels,domains):
    result=[]
    for d,(lo,hi) in enumerate(zip(BOUNDARIES,BOUNDARIES[1:])):
        mask=domains==d
        a=scores[mask,lo:hi].astype("float64")
        target=labels[mask]-lo
        corr=(a.argmax(1)==target)
        stable=a-a.max(1,keepdims=True)
        loss=np.log(np.exp(stable).sum(1))-stable[np.arange(len(target)),target]
        result.append({"n":len(target),"correct":int(corr.sum()),"accuracy":float(corr.mean()),"ce":float(loss.mean())})
    return result


def train_or_test(backend,args,name):
    start=time.perf_counter()
    model=backend(args)
    y_train=model.y["train"]; d_train=model.dom["train"]
    y_test=model.y["test"]; d_test=model.dom["test"]
    if args.mode=="test":
        checkpoint=getattr(args,"checkpoint",None)
        if checkpoint is None:
            local=args.store/"checkpoint.npz"
            checkpoint=local if local.is_file() else args.logs/"checkpoint.npz"
        with np.load(checkpoint,allow_pickle=False) as data:
            weight=model.from_array(data["weight"])
        scores=model.evaluate(weight)
        output=getattr(args,"test_output",None)
        np.save((output or args.store)/"reloaded.npy",scores)
        report=metrics(scores,y_test,d_test)
        write_json((output or args.logs)/"test.json",report)
        print(name,args.policy,"reloaded:",report,flush=True)
        return
    steps=[];stages=[];ranklog=[];evidence={}
    weight=model.initial_weight()
    basis=model.start_basis(weight)
    scores=model.evaluate(weight)
    evidence["initial_logits"]=scores
    stages.append(metrics(scores,y_test,d_test))
    print("initial",stages[-1],flush=True)
    for d in (0,1):
        indices=np.flatnonzero(d_train==d)
        batches=[indices[i:i+args.batch] for i in range(0,len(indices),args.batch)]
        grad=model.gradient(weight,batches,d)
        adapter,adjusted,residual,init_delta=model.initialize(weight,grad,basis,args.rank,d)
        prefix=f"task{d}_"
        evidence[prefix+"grad"]=model.to_array(grad)
        evidence[prefix+"residual"]=model.to_array(residual)
        evidence[prefix+"init_delta"]=model.to_array(init_delta)
        protected_before=model.rank(basis)
        opt=model.optimizer(adapter,args.lr,args.epochs,len(batches))
        losses=[]
        for e in range(args.epochs):
            for k,ix in enumerate(batches):
                value,lr=model.step(ix,d,adjusted,adapter,opt,len(losses),args.epochs*len(batches),args.lr)
                losses.append(value)
                steps.append({"domain":d,"epoch":e+1,"batch":k+1,"loss":value,"lr":lr})
            print(name,args.policy,"task",d,"epoch",e+1,"loss",float(np.mean(losses[-len(batches):])),flush=True)
        weight=model.merge(adjusted,adapter)
        if args.policy=="history":basis=model.extend(basis,d)
        ranklog.append([protected_before,model.rank(basis)])
        scores=model.evaluate(weight)
        stages.append(metrics(scores,y_test,d_test))
        print(name,args.policy,"domain",d,stages[-1],"rank",ranklog[-1],flush=True)
        evidence[prefix+"losses"]=np.array(losses)
        evidence[prefix+"weight"]=model.to_array(weight)
        evidence[prefix+"logits"]=scores
    np.savez_compressed(args.store/"checkpoint.npz",weight=model.to_array(weight))
    np.savez_compressed(args.store/"evidence.npz",**evidence)
    write_json(args.logs/"logs.json",{"backend":name,"version":model.version,"policy":args.policy,
               "svd":getattr(args,"svd","exact"),
               "batch":args.batch,"epochs":args.epochs,"lr":args.lr,"rank":args.rank,
               "stages":stages,"protected_ranks":ranklog,"steps":steps,"seconds":time.perf_counter()-start})

