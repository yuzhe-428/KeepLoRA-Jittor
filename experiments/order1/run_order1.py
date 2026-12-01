"""Run the 11 Jittor stages and cross-domain evaluation from a prepared dataset tree (Linux)."""
import argparse
import fcntl
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ORDER = ('Aircraft','Caltech101','CIFAR100','DTD','EuroSAT','Flowers','Food','MNIST','OxfordPet','StanfordCars','SUN397')


def invoke(script, *args):
    subprocess.run([sys.executable, '-u', str(HERE / script), *map(str,args)], check=True)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(4 << 20),b''):
            h.update(part)
    return h.hexdigest()


def stage_complete(folder, domain):
    boundary_path=folder/'boundary.json'
    if not boundary_path.is_file():
        return False
    boundary=json.loads(boundary_path.read_text())
    if boundary['domain'] != domain:
        raise ValueError(f'Expected {domain} at {folder}')
    for filename, key in [('merged_attention.npz','merged_sha256'),('history_basis.npz','basis_sha256')]:
        if digest(folder/filename) != boundary[key]:
            raise ValueError(f'Checkpoint checksum mismatch at {folder/filename}')
    return (folder/'test.json').is_file() and (domain=='Aircraft' or (folder/'stage_complete.json').is_file())


def run(work, aircraft, datasets):
    inventory = []
    first = work/'01-Aircraft'
    first.mkdir(exist_ok=True)
    initial=HERE/'first_init/initial.npz'
    saved=first/'initial.npz'
    if not saved.exists():
        tmp=first/'initial.copying'
        shutil.copyfile(initial,tmp)
        tmp.replace(saved)
    if digest(saved) != digest(initial):
        raise ValueError('First-stage adapter initialization differs')
    if not stage_complete(first,'Aircraft'):
        if not (first/'test.json').is_file():
            invoke('Aircraft/train_stage.py','train','--project',REPO,'--data',aircraft,'--out',first,'--device','cuda',
                   '--order',HERE/'first_init/order.npz','--micro',2,'--text-chunk',8,'--checkpoint-every',2)
        invoke('Aircraft/recover_witness.py','--stage',first,'--data',aircraft,'--project',REPO,'--ensure-test')
        invoke('Aircraft/export_boundary.py','--stage',first,'--data',aircraft,'--project',REPO,'--device','cuda','--micro',2)
    inventory.append(dict(domain='Aircraft',stage=str(first),manifest=str(first/'manifest.json')))
    previous = first
    for i,domain in enumerate(ORDER[1:],2):
        stage=work/f'{i:02d}-{domain}'
        manifest=(datasets/domain/'domain.json').resolve(strict=True)
        if not stage_complete(stage,domain):
            invoke('顺序一/run_domain.py','--domain',manifest,'--previous',previous,'--out',stage,'--project',REPO,
                   '--device','cuda','--micro',8,'--text-chunk',8,'--checkpoint-every',2)
        inventory.append(dict(domain=domain,stage=str(stage),manifest=str(manifest)))
        previous=stage
    path=work/'inventory.json'
    path.write_text(json.dumps(inventory,indent=2))
    invoke('顺序一/evaluate_matrix.py','--inventory',path,'--aircraft-data',aircraft,'--out',work/'matrix',
           '--project',REPO,'--batch',8,'--device','cuda')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--aircraft-data',required=True,type=Path)
    p.add_argument('--prepared',required=True,type=Path)
    p.add_argument('--work',required=True,type=Path)
    args=p.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    with (args.work/'.order1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.work.resolve(),args.aircraft_data.resolve(strict=True),args.prepared.resolve(strict=True))

