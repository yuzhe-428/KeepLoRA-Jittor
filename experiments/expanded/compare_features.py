"""Measure agreement between two independently computed sets of frozen CLIP activations."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def main():
    folder=ROOT/"data/expanded"
    record={}
    with np.load(folder/"jittor_fixture.npz",allow_pickle=False) as jt, np.load(folder/"torch_fixture.npz",allow_pickle=False) as th:
        for key in ("task_train","task_test","y_train","y_test"):
            if not np.array_equal(jt[key],th[key]):
                raise ValueError(f"Sample order mismatch: {key}")
        for key in ("text_features","x_train","x_test","res_train","res_test","mem0","mem1","embedding_train","embedding_test"):
            a,b=jt[key],th[key]
            if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f"Invalid activations: {key}")
            delta=np.abs(a-b)
            record[key]=dict(shape=list(a.shape),max_abs=float(delta.max()),mean_abs=float(delta.mean(dtype=np.float64)))
    out=ROOT/"results/expanded/native_features.json"
    out.write_text(json.dumps(record,indent=2),encoding="utf8")
    print(json.dumps(record,indent=2))


if __name__=="__main__":
    main()

