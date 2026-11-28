"""Verify the double Jittor GEMM forward and gradients on rectangular matrices."""
import argparse
import json
from pathlib import Path

import jittor as jt
import numpy as np

from jittor_double_blas import mm


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    jt.flags.auto_convert_64_to_32=0
    rng=np.random.default_rng(41)
    tests=[]
    for batch in ((),(2,)):
        for ta in (False,True):
            for tb in (False,True):
                a=rng.normal(size=(*batch,*( (5,3) if ta else (3,5) )))
                b=rng.normal(size=(*batch,*( (4,5) if tb else (5,4) )))
                upstream=rng.normal(size=(*batch,3,4))
                left=a.swapaxes(-1,-2) if ta else a
                right=b.swapaxes(-1,-2) if tb else b
                expect_a=upstream@right.swapaxes(-1,-2)
                if ta: expect_a=expect_a.swapaxes(-1,-2)
                expect_b=left.swapaxes(-1,-2)@upstream
                if tb: expect_b=expect_b.swapaxes(-1,-2)
                x,y=jt.array(a).start_grad(),jt.array(b).start_grad()
                out=mm(x,y,ta,tb)
                dx,dy=jt.grad((out*jt.array(upstream)).sum(),[x,y])
                errors=[float(np.abs(v.numpy()-w).max()) for v,w in
                        ((out,left@right),(dx,expect_a),(dy,expect_b))]
                tests.append(dict(batch=list(batch),transpose_a=ta,transpose_b=tb,
                                  forward_max_abs=errors[0],grad_a_max_abs=errors[1],grad_b_max_abs=errors[2]))
    maximum=max(max(t[k] for k in ('forward_max_abs','grad_a_max_abs','grad_b_max_abs')) for t in tests)
    result=dict(seed=41,precision='float64',cases=tests,maximum_error=maximum)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(f'{len(tests)} cases, maximum forward/gradient error {maximum:.3g}')
    if not maximum < 1e-12:
        raise RuntimeError('Double GEMM verification failed')


if __name__=='__main__':
    main()

