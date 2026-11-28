"""Expanded Jittor training/testing from the independently encoded frozen features."""
import sys
import numpy as np
import jittor as jt
from jittor import nn
from protocol import BOUNDARIES, ROOT, cli, train_or_test
sys.path.insert(0,str(ROOT))
from jittor_experiment import Experiment
from jittor_model import KeepAdapter,AdamW,extend_basis,protected_pretrained_basis,one_cycle


class JittorPort:
    version=jt.__version__
    def __init__(self,args):
        self.ref=Experiment(args.fixture)
        self.dom,self.y=self.ref.domains,self.ref.labels

    @staticmethod
    def to_array(t):return t.numpy()
    @staticmethod
    def from_array(t):return jt.array(t).stop_grad()

    def initial_weight(self):return self.ref.weight

    def start_basis(self,weight):return protected_pretrained_basis(weight)

    def rank(self,basis):return basis.shape[1]

    def extend(self,basis,domain):return extend_basis(basis,self.ref.mem[domain])

    def evaluate(self,weight):
        outputs=[]
        with jt.no_grad():
            for start in range(0,len(self.y["test"]),64):
                sl=slice(start,start+64)
                a=self.ref.model.logits(self.ref.x["test"][sl],self.ref.res["test"][sl],weight)
                outputs.append(a.numpy())
        return np.concatenate(outputs)

    def loss(self,indices,domain,weight,adapter=None):
        ix=jt.array(indices.astype("int32"))
        lo,hi=BOUNDARIES[domain:domain+2]
        pred=self.ref.model.logits(self.ref.x["train"][ix],self.ref.res["train"][ix],weight,adapter)
        truth=jt.array((self.y["train"][indices]-lo).astype("int32"))
        return nn.cross_entropy_loss(pred[:,lo:hi],truth)

    def gradient(self,weight,batches,domain):
        w=weight.clone().detach().start_grad()
        g=jt.zeros_like(w).stop_grad()
        for ix in batches:
            grad=jt.grad(self.loss(ix,domain,w),w).detach().stop_grad()
            g=(g+grad).detach().stop_grad()
            g.sync()
        return (g/len(batches)).detach().stop_grad()

    def initialize(self,weight,grad,basis,rank,domain):
        adapter=KeepAdapter(grad,basis,rank)
        delta=adapter.delta().detach().stop_grad()
        adjusted=(weight-delta).detach().stop_grad()
        return adapter,adjusted,adapter.residual,delta

    def optimizer(self,adapter,lr,epochs,batches):return AdamW(adapter.b)

    def step(self,indices,domain,adjusted,adapter,optimizer,i,total,max_lr):
        loss=self.loss(indices,domain,adjusted,adapter)
        grad=jt.grad(loss,adapter.b).detach().stop_grad()
        value=loss.item()
        lr,beta1=one_cycle(i,total,max_lr)
        adapter.b=optimizer.step(adapter.b,grad,lr,beta1)
        return value,lr

    def merge(self,weight,adapter):return (weight+adapter.delta()).detach().stop_grad()

if __name__=="__main__":
    train_or_test(JittorPort,cli("jittor"),"jittor")

