"""Recompute the protected subspaces from each phase's independently stored factors."""
import argparse
from pathlib import Path
import json

import jittor as jt
import numpy as np

from jittor_run import Run, key_name, immutable
from jittor_towers import ROOT
from jittor_model import protected_pretrained_basis


def legacy_count(sig, total):
    energy = np.square(sig)
    accum = (total - energy.sum()) / total
    add = 0
    for fat in energy:
        if accum >= .99:
            break
        accum += fat / total
        add += 1
    return add


def count_and_margins(sig, total):
    energy = np.square(sig.astype(np.float64))
    tail = np.concatenate((np.cumsum(energy[::-1], dtype=np.float64)[::-1], [0.0]))
    by_n = 1.0 - tail / total
    count = int(np.flatnonzero(by_n >= .99)[0])
    return {'added': count, 'fraction_before':float(by_n[max(0,count-1)]), 'fraction_after':float(by_n[count])}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=ROOT/'results/multilayer/jittor_stable')
    cli.add_argument('--inputs', type=Path, default=ROOT/'data/multilayer/inputs.npz')
    cli.add_argument('--weights', type=Path, default=ROOT/'data/clip_weights.npz')
    cli.add_argument('--keys', nargs='+', default=['vis.7.k','vis.9.k','vis.10.k'])
    cli.add_argument('--first', type=int, default=0)
    cli.add_argument('--rank', type=int, default=16)
    cli.add_argument('--batch', type=int, default=4)
    args=cli.parse_args()
    args.mode='space_audit'
    run=Run(args)
    weights=run.model.weights.copy()
    selected=[k for k in run.keys if key_name(k) in args.keys]
    if len(selected)!=len(set(args.keys)):
        raise ValueError('Unknown projection key')
    basis={k:immutable(protected_pretrained_basis(weights[k], .85 if k[0]=='v' else .2)) for k in selected}
    evidence, metrics = {}, {}
    with np.load(args.out/'factors.npz',allow_pickle=False) as disk, jt.no_grad():
        for domain in range(2):
            for k in weights:
                name=f'task{domain}_'+key_name(k)
                a,b0,b1=(jt.array(disk[name+suf]).stop_grad() for suf in ('.A','.B0','.B1'))
                d0=(a@b0).transpose(0,1)*(1/a.shape[1])
                d1=(a@b1).transpose(0,1)*(1/a.shape[1])
                weights[k]=immutable((weights[k]-d0)+d1)
            mem=run.collect_features(domain, weights)
            for k in selected:
                ident=f'task{domain}.'+key_name(k)
                feat=mem[k[0],k[1], 'o' if k[2]=='o' else 'qkv']
                p=basis[k]
                x=feat.numpy().copy()
                evidence[ident+'.features']=x
                evidence[ident+'.basis_before']=p.numpy().copy()
                r=feat-(p@p.transpose(0,1))@feat
                u,s,_=jt.linalg.svd(r)
                _,original_s,_=jt.linalg.svd(feat)
                sig=s.numpy().copy()
                original=original_s.numpy().copy()
                total_old=float((feat*feat).sum().item())
                x64=x.astype(np.float64)
                total64=float(np.einsum('ij,ij->',x64,x64))
                svd32=float(np.square(original).sum())
                count_old=legacy_count(sig,total_old)
                counts={label:count_and_margins(sig,tot) for label,tot in
                        [('jittor_reduction',total_old),('frobenius64',total64),('svd_energy',svd32)]}
                result=dict(before=int(p.shape[1]),online_added=count_old,total_jittor=total_old,
                            total_frobenius64=total64,total_svd=svd32,counts=counts)
                metrics[ident]=result
                evidence[ident+'.residual_singular']=sig
                run.log(f'{ident} rank {p.shape[1]} + {count_old}, float64 + {counts["frobenius64"]["added"]}')
                if count_old:
                    basis[k]=immutable(jt.concat((p,u[:,:count_old]),dim=1))
            del mem
    np.savez_compressed(args.out/'space_audit.npz',**evidence)
    (args.out/'space_audit.json').write_text(json.dumps(metrics,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()

