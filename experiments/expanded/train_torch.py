"""Expanded PyTorch reference; v1 gradient subspaces and KeepLoRA adapter."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from protocol import BOUNDARIES, ROOT, cli, train_or_test
sys.path.insert(0,str(ROOT))
from torch_baseline import Reference, asarray
from prepare_data import source_module


class TorchPort:
    version=torch.__version__
    to_array=staticmethod(asarray)
    from_array=staticmethod(torch.from_numpy)
    def __init__(self,args):
        torch.set_num_threads(args.threads)
        self.svd=getattr(args,"svd","upstream")
        self.ref=Reference(args.fixture)
        self.d=self.ref.d
        self.dom={s:self.d["task_"+s].numpy() for s in ("train","test")}
        self.y={s:self.d["y_"+s].numpy() for s in ("train","test")}
        code=ROOT/"upstream/MTIL/model"
        self.module=source_module(code/"peft_modules.py","upstream_low_rank").KeepLoRA
        self.basis_type=source_module(code/"prin_subspace.py","upstream_basis").PrinSubspace

    def initial_weight(self):return self.d["weight"].clone()

    def start_basis(self,weight):
        store=self.basis_type(["vit_o"],lambda msg:None)
        store.update_prin_subspace({"vit_o":[weight]},{"vit_o":.85})
        return store

    def rank(self,store):return store.prin_subspace_dict["vit_o"][0].shape[1]

    def extend(self,store,domain):
        store.update_prin_subspace({"vit_o":[self.d[f"mem{domain}"]]},{"vit_o":.99})
        return store

    @torch.no_grad()
    def evaluate(self,weight):
        logits=[self.ref.logits(x,r,weight) for x,r in zip(self.d["x_test"].split(64),self.d["res_test"].split(64))]
        return torch.cat(logits).numpy()

    def loss(self,indices,domain,weight,adapter=None):
        lo,hi=BOUNDARIES[domain:domain+2]
        scores=self.ref.logits(self.d["x_train"][indices],self.d["res_train"][indices],weight,adapter)
        return F.cross_entropy(scores[:,lo:hi],self.d["y_train"][indices].long()-lo)

    def gradient(self,weight,batches,domain):
        w=weight.detach().clone().requires_grad_(True)
        g=torch.zeros_like(w)
        for ix in batches:g+=torch.autograd.grad(self.loss(ix,domain,w),w)[0]
        return g/len(batches)

    def initialize(self,weight,grad,store,rank,domain):
        basis=store.prin_subspace_dict["vit_o"][0]
        residual=grad.T-(basis@basis.T)@grad.T
        torch.manual_seed(42+domain)
        if self.svd=="upstream":
            u,s,v=torch.svd_lowrank(residual,q=4*rank,niter=4)
            vh=v.T
        else:
            u,s,vh=torch.linalg.svd(residual,full_matrices=False)
        a=u[:,:rank]; b=vh[:rank]*s[:rank,None]
        signs=a[a.abs().argmax(dim=0),torch.arange(rank)].sign()
        adapter=self.module(768,768,r=rank,lora_alpha=1,use_rslora=False,dtype=torch.float32)
        with torch.no_grad():
            adapter.lora_A.copy_(a*signs);adapter.lora_B.copy_(b*signs[:,None])
            init_delta=adapter.get_delta_weight()
            adjusted=weight-init_delta
        return adapter,adjusted,residual,init_delta

    def optimizer(self,adapter,lr,epochs,batches):
        opt=torch.optim.AdamW([adapter.lora_B],lr=lr,weight_decay=.01)
        sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,epochs=epochs,steps_per_epoch=batches)
        return opt,sched

    def step(self,indices,domain,adjusted,adapter,optimizer,i,total,max_lr):
        opt,sched=optimizer
        opt.zero_grad()
        loss=self.loss(indices,domain,adjusted,adapter)
        loss.backward()
        lr=opt.param_groups[0]["lr"]
        opt.step();sched.step()
        return float(loss.detach()),lr

    def merge(self,weight,adapter):return (weight+adapter.get_delta_weight()).detach()


if __name__=="__main__":
    train_or_test(TorchPort,cli("torch"),"torch")


