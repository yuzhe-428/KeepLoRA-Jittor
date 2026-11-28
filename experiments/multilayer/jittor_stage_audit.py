"""Audit both stored task-1 calibrations with the independently rebuilt task-0 basis."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--original', required=True, help='Fingerprint of the weights before restart')
    parser.add_argument('--reloaded', required=True, help='Fingerprint after loading task-0 factors')
    args = parser.parse_args()
    dirs = [p for p in (args.out/'recovery').iterdir() if p.is_dir()]
    recovery = next(p for p in dirs if (p/f'protected-after-0-{args.reloaded}.npz').exists())
    results = {}
    with np.load(recovery/f'protected-after-0-{args.reloaded}.npz') as bases, \
         np.load(recovery/f'calibration-1-{args.original}.npz') as old, \
         np.load(recovery/f'calibration-1-{args.reloaded}.npz') as new:
        for key in bases.files:
            x, y, p = old[key], new[key], bases[key]
            g = np.ascontiguousarray(x.T)
            residual = g - (p @ p.T) @ g
            if not all(np.isfinite(a).all() for a in (x,y,p,residual)):
                raise ValueError(f'Non-finite input at {key}')
            driver = 'gesdd'
            try:
                u, s, vh = np.linalg.svd(residual, full_matrices=False)
            except np.linalg.LinAlgError:
                from jittor_double_blas import gesvd
                driver = 'gesvd'
                u, s, vh = gesvd(residual)
            results[key] = dict(gradient_max_difference=float(np.max(np.abs(x-y))),
                                gradient_relative_difference=float(np.linalg.norm(x-y)/np.linalg.norm(y)),
                                reconstruction_relative_error=float(np.linalg.norm((u*s)@vh-residual)/np.linalg.norm(residual)),
                                driver=driver)
    summary = dict(original=args.original, reloaded=args.reloaded, projections=len(results),
                   task1_original_and_reloaded_gradient_batches=[5,5],
                   gradient_max_difference=max(v['gradient_max_difference'] for v in results.values()),
                   gradient_max_relative_difference=max(v['gradient_relative_difference'] for v in results.values()),
                   maximum_svd_reconstruction_relative_error=max(v['reconstruction_relative_error'] for v in results.values()),
                   gesvd_fallback_layers=[k for k,v in results.items() if v['driver']=='gesvd'],
                   per_projection=results)
    (args.out/'svd_recovery_audit.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print({k:v for k,v in summary.items() if k!='per_projection'})


if __name__=='__main__':
    main()
