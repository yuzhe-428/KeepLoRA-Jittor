"""Train a single MTIL Order-I domain from a verified prior KeepLoRA boundary."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path, PureWindowsPath
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
AIRCRAFT = ROOT / "Aircraft"
sys.path.insert(0,str(AIRCRAFT))
from train_stage import Stage, MEAN, STD, PREVIOUS, atomic_json, atomic_npz, chunks, fixed, label, load_orders, sha
from full_pair import exclusive

# Author Order I, epoch counts and torchvision train/test sizes.
PROTOCOL = {
    "Aircraft": (100,3334,3333,10), "Caltech101": (101,6941,1736,10),
    "CIFAR100": (100,50000,10000,10), "DTD": (47,1880,1880,10), "EuroSAT": (10,21600,5400,10),
    "Flowers": (102,1020,6149,10), "Food": (101,75750,25250,10), "MNIST": (10,60000,10000,10),
    "OxfordPet": (37,3680,3669,10), "StanfordCars": (196,8144,8041,10), "SUN397": (397,87003,21751,5),
}


def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain",type=Path,required=True)
    p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--project",type=Path,default=PREVIOUS)
    p.add_argument("--weights",type=Path)
    p.add_argument("--kernel",type=Path,default=ROOT/"计图训练内核")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--micro",type=int,default=2)
    p.add_argument("--text-chunk",type=int,default=8)
    p.add_argument("--checkpoint-every",type=int,default=2)
    p.add_argument("--order",type=Path,help="Optional shared calibration and per-epoch permutations")
    p.add_argument("--inspect",action="store_true",help="Verify dataset and prior model, then stop before training")
    p.add_argument("--inspect-small-previous",action="store_true",help="Inspect an archived small first-domain boundary")
    a=p.parse_args()
    a.weights=a.weights or a.project/"data"/"clip_weights.npz"
    a.first,a.rank,a.batch,a.seed=0,16,64,42
    if min(a.micro,a.text_chunk,a.checkpoint_every)<1:
        p.error("Chunk sizes and checkpoint interval must be positive")
    if a.inspect_small_previous and not a.inspect:
        p.error("A small predecessor may be used only with --inspect")
    if a.out.resolve() in (a.previous.resolve(),a.domain.resolve().parent):
        p.error("Choose a distinct output folder")
    return a


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def tokenize(project,prompts):
    source=project/"upstream/MTIL/clip/simple_tokenizer.py"
    spec=importlib.util.spec_from_file_location("original_clip_tokenizer",source)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tok=mod.SimpleTokenizer()
    tokens=np.zeros((len(prompts),77),np.int32)
    for i,p in enumerate(prompts):
        ids=[tok.encoder["<|startoftext|>"]]+tok.encode(p)+[tok.encoder["<|endoftext|>"]]
        if len(ids)>77:
            raise ValueError(f"Prompt exceeds CLIP's length at class {i}")
        tokens[i,:len(ids)]=ids
    return tokens


def image_to_clip(im):
    w,h=im.size
    size=(224,int(h*224/w)) if w<=h else (int(w*224/h),224)
    if im.size!=size:
        im=im.resize(size,Image.Resampling.BICUBIC)
    x,y=round((size[0]-224)/2),round((size[1]-224)/2)
    im=im.crop((x,y,x+224,y+224)).convert("RGB")
    return np.ascontiguousarray(((np.asarray(im,dtype=np.float32)/255.-MEAN)/STD).transpose(2,0,1))


class DomainData:
    def __init__(self,path):
        self.path=path.resolve()
        self.root=self.path.parent
        self.raw=read(path)
        self.name=self.raw["name"]
        if self.name not in PROTOCOL:
            raise ValueError(f"Unknown MTIL task: {self.name}")
        self.classes=self.raw["classes"]; self.prompts=self.raw["prompts"]
        if (not all(isinstance(v,str) and v.strip() for v in self.classes+self.prompts) or
            len(self.classes)!=len(set(self.classes)) or len(self.prompts)!=len(self.classes)):
            raise ValueError("Invalid class labels or prompt ordering")
        self.lists={}; self.paths={}; self.arrays={}
        refs=set()
        for split in ("train","test"):
            rows=self.raw[split]
            self.lists[split]=rows
            ids=set()
            for r in rows:
                ident=r["id"]; target=r["label"]; name=r["path"]
                if not isinstance(ident,(str,int)) or isinstance(ident,bool) or str(ident) in ids:
                    raise ValueError(f"Duplicate or invalid {split} identifier {ident!r}")
                ids.add(str(ident))
                if type(target) is not int or not 0<=target<len(self.classes):
                    raise ValueError(f"Invalid class for {ident!r}")
                if not isinstance(name,str) or Path(name).is_absolute() or PureWindowsPath(name).drive:
                    raise ValueError(f"Expected a manifest-relative path for {ident}")
                if name not in self.paths:
                    source=(self.root/name).resolve(strict=True)
                    if not source.is_file():
                        raise ValueError(f"Missing image data at {source}")
                    self.paths[name]=source
                    if source.suffix.lower()==".npy":
                        arr=np.load(source,allow_pickle=False,mmap_mode="r")
                        if arr.dtype!=np.uint8 or arr.ndim not in (3,4) or (arr.ndim==4 and arr.shape[-1] not in (1,3,4)):
                            raise ValueError(f"Expected uint8 NHW or NHWC image array: {source}")
                        self.arrays[name]=arr
                index=r.get("index")
                if name in self.arrays:
                    if type(index) is not int or not 0<=index<len(self.arrays[name]):
                        raise ValueError(f"Invalid shared-array row for {ident}")
                elif index is not None:
                    raise ValueError(f"Unexpected image-file index for {ident}")
                ref=(self.paths[name],index)
                if ref in refs:
                    raise ValueError(f"Duplicated training/test source sample: {ref}")
                refs.add(ref)
        nc,nt,ne,_=PROTOCOL[self.name]
        actual=len(self.classes),len(self.lists["train"]),len(self.lists["test"])
        if actual!=(nc,nt,ne):
            raise ValueError(f"{self.name} class/train/test counts {actual}, expected {(nc,nt,ne)}")
        # Hash unique source files once; row mapping, labels, source path and prompt order are in the manifest digest.
        hashed=hashlib.sha256()
        for name in sorted(self.paths):
            hashed.update(name.encode("utf8")+b"\0"+bytes.fromhex(sha(self.paths[name])))
        self.content_digest=hashed.hexdigest()

    def images(self,split,indices):
        images=[]
        for i in indices:
            row=self.lists[split][int(i)]
            name=row["path"]
            if name not in self.arrays:
                with Image.open(self.paths[name]) as im:
                    # Torchvision's Caltech101 passes the original mode to the transform.
                    # The other file-backed datasets convert to RGB in the dataset loader.
                    img=image_to_clip(im if self.name=="Caltech101" else im.convert("RGB"))
            else:
                raw=self.arrays[name][row["index"]]
                if raw.ndim==3 and raw.shape[-1]==1:
                    raw=raw[:,:,0]
                # Follow torchvision's PIL resize and centre crop before converting grayscale to RGB.
                img=image_to_clip(Image.fromarray(raw))
            images.append(img)
        return np.stack(images)


def previous_model(a,next_name):
    order=list(PROTOCOL)
    if next_name==order[0]:
        raise ValueError("Use the Aircraft first-domain runner for the first task")
    required=order[order.index(next_name)-1]
    prev=read(a.previous/"boundary.json"); old=read(a.previous/"manifest.json")
    if "domain" not in prev and old.get("task")=="MTIL Order I / Aircraft stage 1":
        prev["domain"]="Aircraft"
    expected_steps=math.ceil(PROTOCOL[required][1]/64)*PROTOCOL[required][3]
    if prev["domain"]!=required or prev["projections"]!=96 or prev["feature_threshold"]!=.99:
        raise ValueError("Incorrect predecessor or incomplete 96-projection boundary")
    if not a.inspect_small_previous and (old.get("protocol") is not True or prev["training_steps"]!=expected_steps):
        raise ValueError("Previous domain is missing full-protocol training")
    shapes={f"{t}.{i}.{p}":dim for t,dim in (("v",768),("t",512)) for i in range(12) for p in "qkvo"}
    for filename,checksum,is_basis in (("merged_attention.npz","merged_sha256",False),("history_basis.npz","basis_sha256",True)):
        path=a.previous/filename
        if sha(path)!=prev[checksum]:
            raise ValueError(f"Wrong predecessor checksum for {filename}")
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!=set(shapes) or set(prev["ranks"])!=set(shapes):
                raise ValueError("Projection keys differ from required dual-tower attention keys")
            for key,width in shapes.items():
                mat=z[key]
                rank0,rank1=prev["ranks"][key]
                if not 0<rank0<=rank1<=width or mat.shape!=(width,rank1 if is_basis else width) or mat.dtype!=np.float32 or not np.isfinite(mat).all():
                    raise ValueError(f"Invalid predecessor {key} in {filename}")
    return prev


def check_orders(a,n):
    orders=load_orders(a,n)
    h=hashlib.sha256()
    for rows in orders.values():
        h.update(np.ascontiguousarray(rows,dtype="<i8").tobytes())
    return orders,h.hexdigest()


class ContinuedStage(Stage):
    def __init__(self,a,store,ids,orders):
        self.store=store
        train,test=([(str(r["id"]),r["label"]) for r in store.lists[split]] for split in ("train","test"))
        super().__init__(a,(train,test,ids,orders))
        self.basis=np.load(a.previous/"history_basis.npz",allow_pickle=False)
        with np.load(a.previous/"merged_attention.npz",allow_pickle=False) as z:
            self.model.weights={k:fixed(self.jt.array(z[label(k)])) for k in self.keys}

    def prior(self,key,weight):
        return fixed(self.jt.array(self.basis[label(key)]))

    def pixels(self,rows,idx):
        if rows is not self.train and rows is not self.test:
            raise ValueError("Unrecognized row list")
        mat=self.store.images("train" if rows is self.train else "test",idx)
        return self.model.prepare(self.jt.array(mat),"v")

    def initial(self):
        from official_init import projected_init
        path=self.a.out/"initial.npz"
        if path.exists():
            return
        grads=self.calibration()
        factors={}
        rng=np.random.default_rng(self.a.seed)
        for k,w in self.model.weights.items():
            basis=self.prior(k,w)
            sketch=rng.standard_normal((w.shape[1],4*self.a.rank),dtype=np.float32)
            adapter=projected_init(self.jt.array(grads.pop(k)),basis,self.a.rank,self.jt.array(sketch))
            factors[label(k)+".A"]=adapter.a.numpy().copy()
            factors[label(k)+".B0"]=adapter.b.numpy().copy()
        atomic_npz(path,factors)

    def test_and_export(self,steps):
        from domain_memory import export_memory
        a=self.a
        base,adapters,_,done,losses=self.restore(False)
        if done!=steps or len(losses)!=steps or not np.isfinite(losses).all():
            raise ValueError("Training checkpoint has incomplete or nonfinite losses")
        witness=a.out/"live_logits.npz"
        with self.jt.no_grad():
            if not witness.exists():
                group=np.arange(min(8,len(self.test)))
                text=self.frozen_text(base,adapters)
                parts=[]
                for rows in chunks(group,a.micro):
                    x=self.model.tail(self.pixels(self.test,rows),"v",base,adapters)
                    parts.append(((self.scale*x) @ text.transpose(0,1)).numpy())
                atomic_npz(witness,{"rows":group,"scores":np.concatenate(parts)})
            merged={k:fixed(base[k]+adapters[k].delta()) for k in self.keys}
            text=self.frozen_text(merged)
            blockdir=a.out/"test_scores"
            blockdir.mkdir(exist_ok=True)
            signature=sha(a.out/"training.npz")
            n=len(self.test); c=len(self.store.classes)
            all_scores=np.empty((n,c),dtype=np.float32)
            for group in chunks(np.arange(n),64):
                first,last=int(group[0]),int(group[-1])
                path=blockdir/f"{first:06d}-{last:06d}.npz"
                if not path.exists():
                    parts=[]
                    for rows in chunks(group,a.micro):
                        x=self.model.tail(self.pixels(self.test,rows),"v",merged)
                        parts.append(((self.scale*x) @ text.transpose(0,1)).numpy())
                    atomic_npz(path,dict(source=signature,rows=group,logits=np.concatenate(parts)))
                with np.load(path,allow_pickle=False) as z:
                    values=z["logits"]
                    if str(z["source"])!=signature or values.shape!=(len(group),c) or not np.array_equal(z["rows"],group) or not np.isfinite(values).all():
                        raise ValueError(f"Invalid score chunk at row {first}")
                    all_scores[group]=values
            with np.load(witness,allow_pickle=False) as z:
                err=float(abs(all_scores[z["rows"]]-z["scores"]).max())
                sample_count=len(z["rows"])
            if not np.isfinite(err) or err>.005:
                raise ValueError(f"Active/merged reload score discrepancy {err}")
            ids=[r[0] for r in self.test]; targets=np.asarray([r[1] for r in self.test])
            pred=all_scores.argmax(1)
            correct=int((pred==targets).sum())
            atomic_npz(a.out/"test_predictions.npz",dict(ids=ids,targets=targets,predictions=pred,logits=all_scores))
            atomic_json(a.out/"test.json",dict(task=self.store.name,training_step=steps,n=n,correct=correct,
                        accuracy_percent=100*correct/n,reload_rows=sample_count,reload_max_abs_logit=err))
            boundary=a.out/"boundary.json"
            fresh=False
            if boundary.exists():
                prior=read(boundary)
                fresh=(prior["domain"]==self.store.name and prior["training_steps"]==steps and
                       prior["merged_sha256"]==sha(a.out/"merged_attention.npz") and prior["basis_sha256"]==sha(a.out/"history_basis.npz"))
            if not fresh:
                export_memory(self,merged,self.prior,a.out,steps,a.micro,self.store.name)


def main():
    a=args()
    store=DomainData(a.domain)
    a.epochs=PROTOCOL[store.name][3]
    prev=previous_model(a,store.name)
    ids=tokenize(a.project,store.prompts)
    orders,order_digest=check_orders(a,len(store.lists["train"]))
    files=[a.weights,a.kernel/"official_init.py",Path(__file__),AIRCRAFT/"train_stage.py",AIRCRAFT/"domain_memory.py",
           a.project/"frozen_clip.py",a.project/"jittor_model.py",a.project/"experiments/multilayer/jittor_towers.py",
           a.project/"experiments/multilayer/jittor_run.py"]
    hashes={p.name:sha(p) for p in files}
    old=read(a.previous/"manifest.json")
    if old["sha256"][a.weights.name]!=hashes[a.weights.name]:
        raise ValueError("Different base CLIP checkpoint from preceding domain")
    count=len(store.lists["train"])
    steps=math.ceil(count/a.batch)*a.epochs
    profile=dict(task=f"MTIL Order I / {store.name}",domain=store.name,protocol=True,seed=a.seed,device=a.device,precision="float32",
                 previous_domain=prev["domain"],previous_basis=prev["basis_sha256"],previous_weights=prev["merged_sha256"],
                 previous_boundary_sha256=sha(a.previous/"boundary.json"),domain_sha256=sha(a.domain),source_digest=store.content_digest,
                 sha256=hashes,order_sha256=order_digest,token_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                 classes=len(store.classes),prompts=store.prompts,first=a.first,rank=a.rank,epochs=a.epochs,batch=a.batch,
                 micro=a.micro,text_chunk=a.text_chunk,steps_per_epoch=math.ceil(count/a.batch),feature_threshold=.99,
                 calibration_batches=count//a.batch,train_count=count,test_count=len(store.lists["test"]))
    print(f"{prev['domain']} -> {store.name}: {count} train, {profile['test_count']} test; {steps} updates. Prior 96 weights/bases verified.",flush=True)
    if a.inspect:
        return
    sys.path[:0]=[str(a.project/"experiments"/"multilayer"),str(a.project),str(a.kernel)]
    a.out.mkdir(parents=True,exist_ok=True)
    with exclusive(a.out/".domain.lock"):
        manifest=a.out/"manifest.json"
        if manifest.exists() and read(manifest)!=profile:
            raise ValueError("Output manifest differs from this input, configuration or predecessor")
        if not manifest.exists():
            if any(p.name not in (".domain.lock",) for p in a.out.iterdir()):
                raise ValueError("Refusing to reuse unrecognized files without a matching manifest")
            atomic_json(manifest,profile)
        disk_order=a.out/"order.npz"
        if disk_order.exists():
            with np.load(disk_order,allow_pickle=False) as z:
                if set(z.files)!=set(orders) or not all(np.array_equal(z[k],v) for k,v in orders.items()):
                    raise ValueError("Saved stage sample order changed")
        else:
            atomic_npz(disk_order,orders)
        stage=ContinuedStage(a,store,ids,orders)
        try:
            stage.train_stage()
            stage.test_and_export(steps)
            atomic_json(a.out/"stage_complete.json",dict(domain=store.name,previous=prev["domain"],steps=steps,
                        manifest_sha256=sha(manifest),boundary_sha256=sha(a.out/"boundary.json"),
                        test_sha256=sha(a.out/"test_predictions.npz")))
        finally:
            stage.basis.close()


if __name__=="__main__":
    main()

