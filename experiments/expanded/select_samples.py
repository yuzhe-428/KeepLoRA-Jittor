"""Select balanced CIFAR-100 and MNIST subsets and tokenize the two class vocabularies."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))
from prepare_data import SOURCE_SHA256, check_file, normalized_images, pickle_data, read_idx, source_module, tokenize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cifar", type=Path, required=True)
    parser.add_argument("--mnist", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out=PROJECT/"data"/"expanded"
    out.mkdir(parents=True,exist_ok=True)
    for key in ("meta","train","test"):
        check_file(args.cifar/key,SOURCE_SHA256[key])
    names=[v.decode("ascii").replace("_"," ") for v in pickle_data(args.cifar/"meta")[b"fine_label_names"]]
    digits=[f"{i} - {name}" for i,name in enumerate("zero one two three four five six seven eight nine".split())]
    prompts=[f"a photo of a {c}." for c in names]+[f'a photo of the number: "{c}".' for c in digits]
    tokenizer=source_module(PROJECT/"upstream/MTIL/clip/simple_tokenizer.py","expanded_tokenizer").SimpleTokenizer()
    raw={"tokens":tokenize(tokenizer,prompts).numpy()}
    data={"seed":args.seed,"per_class":args.per_class,"classes":names+digits,"prompts":prompts,
          "class_offsets":[0,100,110],"splits":{}}
    rng=np.random.default_rng(args.seed)
    for split in ("train","test"):
        record=pickle_data(args.cifar/split)
        cifar=np.asarray(record[b"data"]).reshape(-1,3,32,32).transpose(0,2,3,1)
        prefix="train" if split=="train" else "t10k"
        digits=read_idx(args.mnist/(prefix+"-images-idx3-ubyte"))
        labels=read_idx(args.mnist/(prefix+"-labels-idx1-ubyte"))
        selected={"row":[],"domain":[],"label":[]}
        for task,(images,y,classes,offset) in enumerate(((cifar,np.asarray(record[b"fine_labels"]),100,0),(digits,labels,10,100))):
            ix=np.concatenate([rng.choice(np.flatnonzero(y==i),args.per_class,replace=False) for i in range(classes)])
            rng.shuffle(ix)
            selected["row"].extend(ix.tolist());selected["domain"].extend([task]*len(ix))
            selected["label"].extend((y[ix].astype(int)+offset).tolist())
            raw[f"{split}_d{task}"]=images[ix]
        data["splits"][split]=selected
    manifest=PROJECT/"results/expanded/samples.json"
    manifest.parent.mkdir(parents=True,exist_ok=True)
    manifest.write_text(json.dumps(data,indent=2),encoding="utf-8")
    np.savez_compressed(out/"raw.npz",**raw)
    for split in ("train","test"):
        n=len(data["splits"][split]["row"])
        arr=np.lib.format.open_memmap(out/(split+"-pixels.npy"),"w+",dtype=np.float32,shape=(n,3,224,224))
        offset=0
        for domain in (0,1):
            images=raw[f"{split}_d{domain}"]
            for start in range(0,len(images),16):
                arr[offset+start:offset+start+len(images[start:start+16])]=normalized_images(images[start:start+16])
            offset+=len(images)
        arr.flush()
        del arr
        print(split,n,flush=True)

if __name__=="__main__":
    main()

