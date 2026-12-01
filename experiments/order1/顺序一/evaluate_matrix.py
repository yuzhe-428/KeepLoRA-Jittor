"""Compute the complete stage-by-domain accuracy matrix from merged Jittor models."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Aircraft"))
from train_stage import PREVIOUS, atomic_json, atomic_npz, chunks, fixed, label, preprocess, sha
from run_domain import DomainData

DOMAINS = ["Aircraft","Caltech101","CIFAR100","DTD","EuroSAT","Flowers","Food","MNIST","OxfordPet","StanfordCars","SUN397"]


class TestFiles(DomainData):
    """Use the training reader's pixel path with only the requested test split loaded."""

    def __init__(self, manifest, domain, rows):
        self.name = domain
        self.lists = {"test": rows}
        self.paths = {name: manifest.parent / name for name in {r["path"] for r in rows}}
        self.arrays = {name: np.load(path, mmap_mode="r", allow_pickle=False)
                       for name, path in self.paths.items() if path.suffix.lower() == ".npy"}


def get_test(domain_path, aircraft_data):
    record = json.loads(domain_path.read_text(encoding="utf-8"))
    if "image_ids_test" in record:
        rows = [{"id":i, "path":str(aircraft_data/"images"/(i+".jpg")), "label":int(y)}
                for i,y in zip(record["image_ids_test"], record["test_targets"])]
        def aircraft_images(indices):
            return np.stack([preprocess(Path(rows[i]["path"])) for i in indices])
        return record["prompts"], rows, aircraft_images
    rows = record["test"]
    files = TestFiles(domain_path, record["name"], rows)
    return record["prompts"], rows, lambda indices: files.images("test", indices)


def tokens(project, prompts):
    spec = importlib.util.spec_from_file_location("v1_tokenizer", project/"upstream/MTIL/clip/simple_tokenizer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tok = mod.SimpleTokenizer()
    result = np.zeros((len(prompts),77),dtype=np.int32)
    for i,p in enumerate(prompts):
        words = [tok.encoder["<|startoftext|>"], *tok.encode(p), tok.encoder["<|endoftext|>"]]
        if len(words)>77:
            raise ValueError(f"Long prompt: {p}")
        result[i,:len(words)] = words
    return result


def evaluate(jt, model, weights, manifest, target, project, batch, fingerprint, aircraft_data):
    prompts, rows, read_pixels = get_test(manifest, aircraft_data)
    ids = [r["id"] for r in rows]
    expected = np.array([r["label"] for r in rows], dtype=np.int32)
    if not rows or len(set(ids)) != len(rows) or expected.min()<0 or expected.max()>=len(prompts):
        raise ValueError(f"Invalid test rows {manifest}")
    reader_sources = [Path(__file__), Path(__file__).with_name("run_domain.py"), ROOT / "Aircraft" / "train_stage.py"]
    signature = hashlib.sha256((fingerprint + sha(manifest) + "".join(sha(f) for f in reader_sources)).encode()).hexdigest()
    out = target/"status.json"
    target.mkdir(parents=True, exist_ok=True)
    if out.exists():
        previous = json.loads(out.read_text(encoding="utf-8"))
        if previous["fingerprint"] != signature:
            raise ValueError(f"Stale scores in {out}")
        if previous["complete"]:
            return previous["correct"]/len(rows)
    words = []
    for part in chunks(tokens(project, prompts), 8):
        embeddings = model.prepare(jt.array(part), "t")
        words.append(fixed(model.tail(embeddings,"t",weights,end=part.argmax(1).astype(np.int32))))
    words = fixed(jt.concat(words,dim=0)).transpose(0,1)
    scale = model.weight("logit_scale").exp()
    correct = 0
    for start in range(0,len(rows),128):
        stop = min(len(rows),start+128)
        block = target/f"{start:06d}.npz"
        if not block.exists():
            parts = []
            for ix in chunks(np.arange(start,stop),batch):
                x = read_pixels(ix)
                image = model.tail(model.prepare(jt.array(x), "v"),"v",weights)
                parts.append(((scale*image) @ words).numpy())
            scores = np.concatenate(parts,axis=0)
            if not np.isfinite(scores).all():
                raise FloatingPointError(f"Nonfinite classification score {block}")
            atomic_npz(block,dict(fingerprint=signature,ids=ids[start:stop],scores=scores))
        with np.load(block,allow_pickle=False) as data:
            if str(data["fingerprint"]) != signature or data["ids"].tolist() != ids[start:stop]:
                raise ValueError(f"Mismatched test chunk {block}")
            logits = data["scores"]
            if logits.shape != (stop-start, len(prompts)):
                raise ValueError(f"Missing scores in {block}")
            correct += int((logits.argmax(axis=1)==expected[start:stop]).sum())
        atomic_json(out, dict(complete=(stop==len(rows)),correct=correct,processed=stop,total=len(rows),fingerprint=signature))
    return correct/len(rows)


def summarize(matrix):
    a = np.asarray(matrix)*100
    avg=a.mean(0)
    last=a[-1]
    transfer=[float(a[:i,i].mean()) for i in range(1,a.shape[1])]
    return dict(average=float(avg.mean()),last=float(last.mean()),transfer=float(np.mean(transfer)),
                average_by_domain=avg.tolist(),last_by_domain=last.tolist(),transfer_by_domain=transfer)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--inventory", type=Path, required=True, help="Ordered list of domain, boundary directory, and manifest paths")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--project", type=Path, default=PREVIOUS)
    cli.add_argument("--batch", type=int, default=4)
    cli.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    cli.add_argument("--aircraft-data", type=Path, required=True)
    args=cli.parse_args()
    items=json.loads(args.inventory.read_text(encoding="utf-8"))
    if [r["domain"] for r in items] != DOMAINS:
        raise ValueError("Order-I stage/domain order differs from the author configuration")
    sys.path[:0] = [str(args.project/"experiments/multilayer"),str(args.project)]
    import jittor as jt
    from jittor_towers import DualTower
    jt.flags.use_cuda=int(args.device=="cuda")
    model=DualTower(args.project/"data/clip_weights.npz",0)
    model.trim_text=True
    matrix=[]
    with jt.no_grad():
        for row in items:
            stage=Path(row["stage"])
            boundary=json.loads((stage/"boundary.json").read_text(encoding="utf-8"))
            merged=stage/"merged_attention.npz"
            digest=sha(merged)
            if digest!=boundary["merged_sha256"] or boundary["projections"]!=96:
                raise ValueError(f"Inconsistent model boundary {stage}")
            with np.load(merged,allow_pickle=False) as stored:
                weights={k:fixed(jt.array(stored[label(k)])) for k in model.weights}
            acc=[]
            for col in items:
                location=args.out/row["domain"]/col["domain"]
                a=evaluate(jt, model, weights, Path(col["manifest"]),location,args.project,args.batch,digest,args.aircraft_data)
                print(f"{row['domain']} -> {col['domain']} {a*100:.3f}%", flush=True)
                acc.append(a)
            matrix.append(acc)
    atomic_json(args.out/"顺序一指标.json",summarize(matrix))
    with (args.out/"顺序一准确率.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.writer(stream)
        writer.writerow(["trained_through",*DOMAINS])
        for domain, row in zip(DOMAINS,matrix):
            writer.writerow([domain,*[round(a*100,4) for a in row]])


if __name__ == "__main__":
    main()
