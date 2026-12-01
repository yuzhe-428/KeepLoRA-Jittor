"""Independently classify full Aircraft using the PyTorch-trained factors in Jittor."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import os
import sys
import numpy as np


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--aircraft-data",type=Path,required=True)
    args=parser.parse_args()
    exp=Path(__file__).resolve().parent.parent
    pg=exp.parents[1]
    raw=args.work.resolve()
    out = raw / "diagnostics/torchB_to_jittor"
    out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(exp / "Aircraft"), str(exp / "计图训练内核"), str(pg / "experiments/multilayer"), str(pg)]
    import jittor as jt
    from train_stage import Stage, fixed, chunks, label, sha, atomic_json
    from full_pair import check_source, validate_tokens, score_batches, exclusive
    a = SimpleNamespace(stage=raw/"01-Aircraft", data=args.aircraft_data, out=out,
                        project=pg, test_chunk=64, smoke=False)
    m, names, steps = check_source(a)
    tokens = validate_tokens(a, m, names)
    torch_file = raw / "torch/torch_final.npz"
    own_test = raw / "torch/torch_test.npz"
    native_test = raw / "compare/jittor_test.npz"
    weights = pg / "data/clip_weights.npz"
    hashes = {n:sha(f) for n,f in {"native_initial":a.stage/"initial.npz","torch_final":torch_file,
              "torch_test":own_test, "native_test":native_test, "base":weights, "code":Path(__file__)}.items()}
    source = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    assert hashes["base"] == m["sha256"]["clip_weights.npz"]
    assert hashes["native_initial"] == json.loads((raw/"torch/input.json").read_text())["profile"]["initial_sha256"]
    assert json.loads((raw/"torch/complete.json").read_text())["torch_final_sha256"] == hashes["torch_final"]
    cfg = SimpleNamespace(out=a.stage, data=a.data, weights=weights, device="cuda", first=m["first"],
                          batch=m["batch"], epochs=m["epochs"], text_chunk=m["text_chunk"], micro=m["micro"], seed=m["seed"])
    records = (list(zip(m["image_ids_train"],m["train_targets"])),list(zip(m["image_ids_test"],m["test_targets"])),tokens,{})
    with exclusive(out/"lock"):
        model = Stage(cfg, records)
        base, adapters, _, step, _ = model.restore(False)
        assert step == steps == 530 and jt.flags.use_cuda
        with np.load(torch_file) as archive:
            for key in model.keys:
                b = archive[label(key)]
                assert tuple(b.shape) == tuple(adapters[key].b.shape)
                adapters[key].b = jt.array(b).stop_grad()
        with jt.no_grad():
            merged = {k:fixed(base[k]+adapters[k].delta()) for k in model.keys}
            words = model.frozen_text(merged)
            def predict(images):
                parts = []
                for batch in chunks(images,m["micro"]):
                    emb = model.model.tail(model.model.prepare(jt.array(batch),"v"),"v",merged)
                    parts.append(((model.scale*emb)@words.transpose(0,1)).numpy())
                return np.concatenate(parts)
            got = score_batches(a,m,source,"torchB_jittor",predict)
        result = {}
        with np.load(out/"torchB_jittor_test.npz") as p:
            for tag,path in [("torch_same_B",own_test),("native_original_B",native_test)]:
                with np.load(path) as q:
                    assert np.array_equal(p["ids"],q["ids"]) and np.array_equal(p["targets"],q["targets"])
                    assert np.array_equal(p["pixel_sha256"],q["pixel_sha256"])
                    diff = abs(got-q["logits"])
                    bad = np.flatnonzero(got.argmax(1)!=q["logits"].argmax(1))
                    result[tag]=dict(agree=len(got)-len(bad), max_abs=float(diff.max()),mean_abs=float(diff.mean()),
                                     differing_rows=bad.tolist())
            result["correct"]=int((got.argmax(1)==p["targets"]).sum())
        atomic_json(out/"comparison.json",dict(source=source,hashes=hashes,n=len(got),comparison=result))
        print(result, flush=True)


if __name__ == "__main__":
    main()
