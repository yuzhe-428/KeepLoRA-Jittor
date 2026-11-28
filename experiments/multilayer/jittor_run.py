"""Train and reload dual-tower KeepLoRA from raw CLIP images and tokenized prompts."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import jittor as jt
from jittor import nn
import numpy as np

from jittor_towers import DualTower, ROOT, product
from jittor_model import AdamW, KeepAdapter, one_cycle, protected_pretrained_basis


def key_name(key):
    tower, layer, part = key
    return f"{'vis' if tower == 'v' else 'txt'}.{layer}.{part}"


def dump_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def save_factors(path, factors):
    temporary = path.with_suffix('.partial.npz')
    np.savez_compressed(temporary, **factors)
    temporary.replace(path)


def immutable(tensor):
    return tensor.detach().stop_grad().sync()


def frobenius(tensor):
    return float(((tensor * tensor).sum().sqrt()).item())


class StableAdapter(KeepAdapter):
    """Fix non-identifiable left singular directions when the gradient is rank-deficient."""

    def __init__(self, grad_weight, basis, rank, audit=None):
        from stable_factors import stable_factors
        g = grad_weight.transpose(0, 1)
        self.residual = immutable(g - product(product(basis,basis,True),g))
        residual = self.residual.numpy()
        protected = basis.numpy()
        if not np.isfinite(residual).all() or not np.isfinite(protected).all():
            raise FloatingPointError('Nonfinite protected basis or residual gradient')
        try:
            u, s, vh = np.linalg.svd(residual, full_matrices=False)
        except np.linalg.LinAlgError:
            from jittor_double_blas import gesvd
            u, s, vh = gesvd(residual)
            if audit is not None:
                audit(float(np.linalg.norm((u*s)@vh-residual) / max(np.linalg.norm(residual),np.finfo(s.dtype).tiny)))
        self.effective = min(rank, int(np.sum(s > s[0] * 1e-4)))
        a, b = stable_factors(u, s, vh, protected, residual, rank)
        self.a = jt.array(np.asarray(a, dtype=str(g.dtype))).stop_grad()
        self.b = jt.array(np.asarray(b, dtype=str(g.dtype))).start_grad()
        self.scale = 1.0 / rank

    def __call__(self,x):
        return product(product(x,self.a),self.b)*self.scale

    def delta(self):
        return product(self.a,self.b).transpose(0,1)*self.scale


def update_basis(basis, features):
    """Original energy criterion, with squared Frobenius norm for total energy."""
    residual = features - product(product(basis,basis,True),features)
    x = features.numpy()
    total = float(np.einsum('ij,ij->', x, x, dtype=np.float64))
    if total == 0:
        return basis
    u, singular, _ = jt.linalg.svd(residual)
    energy = np.square(singular.numpy().astype(np.float64))
    tail_energy = np.concatenate((np.cumsum(energy[::-1], dtype=np.float64)[::-1], [0.0]))
    count = int(np.flatnonzero(tail_energy <= 0.01 * total)[0])
    count = min(count, basis.shape[0] - basis.shape[1])
    if count == 0:
        return basis
    return immutable(jt.concat([basis, u[:, :count]], dim=1))


class Run:
    def __init__(self, args):
        self.args = args
        self.out = args.out
        self.out.mkdir(parents=True, exist_ok=True)
        self.precision = getattr(args,'precision','float32')
        if self.precision == 'float64':
            jt.flags.auto_convert_64_to_32=0
        self.model = DualTower(args.weights, args.first,self.precision)
        self.keys = list(self.model.weights)
        self.logfile = self.out / (args.mode + '.log')
        self.started = time.perf_counter()
        if not getattr(args,'resume_after_task0',False):
            self.logfile.write_text('', encoding='utf-8')
        self.log(f'Jittor {jt.__version__}; {self.precision}; blocks {args.first}..11, {len(self.keys)} attention projections; rank {args.rank}')
        self.domains, self.labels = {}, {}
        self.features = {}
        with np.load(args.inputs, allow_pickle=False) as arrays, jt.no_grad():
            self.ids = arrays['tokens'].astype(np.int32)
            self.ends = self.ids.argmax(1).astype(np.int32)
            self.text = immutable(self.model.prepare(jt.array(self.ids), 't'))
            for split in ('train', 'test'):
                self.domains[split] = arrays['task_' + split].astype(np.int32)
                self.labels[split] = arrays['y_' + split].astype(np.int32)
                images = arrays[split + '_images']
                segments = []
                for i in range(0, len(images), args.batch):
                    segments.append(immutable(self.model.prepare(jt.array(images[i:i+args.batch]), 'v')))
                self.features[split] = immutable(jt.concat(segments, dim=0))
        self.classes = []
        for domain in range(2):
            labels = np.unique(self.labels['train'][self.domains['train'] == domain])
            if not np.array_equal(labels, np.arange(labels[0], labels[-1]+1)):
                raise ValueError('The prompts for each domain must occupy consecutive label indices')
            self.classes.append(slice(int(labels[0]), int(labels[-1]) + 1))
        self.model.trim_text = len(self.ids) > 8
        self.recovery = None
        if self.precision=='float64' and len(self.ids)>8 and args.mode=='train':
            dig = hashlib.sha256(f'keep-dual-v1:{args.first}:{args.rank}:{args.batch}:{args.stable_tail}'.encode())
            for source in (args.weights,args.inputs):
                with source.open('rb') as file:
                    for block in iter(lambda: file.read(4*1024*1024), b''):
                        dig.update(block)
            self.recovery = self.out/'recovery'/dig.hexdigest()[:24]
            self.recovery.mkdir(exist_ok=True,parents=True)
        self.log('Native input embeddings ready')

    def log(self, msg):
        msg = f'[{time.perf_counter()-self.started:.1f}s] {msg}'
        print(msg, flush=True)
        with self.logfile.open('a', encoding='utf-8') as log:
            log.write(msg + '\n')

    def text_domain(self, task):
        sl = self.classes[task]
        return self.text[sl], self.ends[sl]

    def wait_if_paused(self):
        marker = self.out/'PAUSE'
        if marker.exists():
            self.log('Paused at a batch boundary')
            while marker.exists():
                time.sleep(2)
            self.log('Resumed at the same batch boundary')

    def batches(self, split, task):
        ix = np.where(self.domains[split] == task)[0]
        return [ix[i:i+self.args.batch] for i in range(0, len(ix), self.args.batch)]

    def loss(self, ix, task, weights, adapters=None):
        words, end = self.text_domain(task)
        v = self.features['train'][jt.array(ix.astype(np.int32))]
        scores = self.model.scores(v, words, end, weights, adapters)
        target = jt.array(self.labels['train'][ix] - self.classes[task].start)
        return nn.cross_entropy_loss(scores, target)

    def evaluate(self, weights):
        widths = [c.stop - c.start for c in self.classes]
        scores = np.full((len(self.domains['test']), max(widths)), -1e4, dtype=self.precision)
        records = []
        with jt.no_grad():
            for domain in range(2):
                text, end = self.text_domain(domain)
                words = immutable(self.model.tail(text, 't', weights, end=end))
                for ix in self.batches('test', domain):
                    self.wait_if_paused()
                    vision = self.features['test'][jt.array(ix.astype(np.int32))]
                    image = self.model.tail(vision, 'v', weights)
                    scores[ix,:widths[domain]] = product(self.model.weight('logit_scale').exp()*image,words,True).numpy()
                mask = self.domains['test'] == domain
                labels = self.labels['test'][mask] - self.classes[domain].start
                correct = int((scores[mask].argmax(axis=1) == labels).sum())
                loss = nn.cross_entropy_loss(jt.array(scores[mask, :widths[domain]]), jt.array(labels)).item()
                records.append(dict(correct=correct, n=int(mask.sum()), accuracy=correct/int(mask.sum()), loss=loss))
        return scores, records

    def store_scores(self, destination, prefix, scores):
        destination[prefix] = scores
        if len(self.ids) > 8:
            for domain, classes in enumerate(self.classes):
                mask = self.domains['test'] == domain
                destination[f'{prefix}_d{domain}'] = scores[mask, :classes.stop-classes.start]

    def gradient_estimate(self, domain, weights):
        trained = {k: weights[k].detach().start_grad() for k in self.keys}
        result = {}
        batches = self.batches('train', domain)
        start = 0
        disk = None
        if self.recovery:
            digest=hashlib.sha256()
            for k in self.keys:
                digest.update(np.ascontiguousarray(weights[k].numpy()).data)
            disk=self.recovery/f'calibration-{domain}-{digest.hexdigest()[:24]}.npz'
            if disk.exists():
                with np.load(disk,allow_pickle=False) as saved:
                    start=int(saved['completed'])
                    result={k:immutable(jt.array(saved[key_name(k)])) for k in self.keys}
                self.log(f'Restored this run\'s calibration batches {start}/{len(batches)} for task {domain}')
        for idx, ix in enumerate(batches):
            if idx<start:
                continue
            self.wait_if_paused()
            loss = self.loss(ix, domain, trained)
            objective = loss / len(batches) if self.precision=='float64' else loss
            grads = jt.grad(objective, list(trained.values()))
            for k, grad in zip(self.keys, grads):
                g = grad.detach().stop_grad()
                result[k] = g if idx == 0 else result[k] + g
            jt.sync_all()
            if disk is not None and ((idx+1)%10==0 or idx+1==len(batches)):
                temp=disk.with_suffix('.partial.npz')
                with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as stream:
                    for k, value in result.items():
                        with stream.open(key_name(k)+'.npy','w',force_zip64=True) as entry:
                            np.lib.format.write_array(entry,value.numpy(),allow_pickle=False)
                    with stream.open('completed.npy','w') as entry:
                        np.lib.format.write_array(entry,np.array(idx+1),allow_pickle=False)
                temp.replace(disk)
            self.log(f'calibration task {domain} batch {idx + 1}/{len(batches)}')
        normalization = 1 if self.precision=='float64' else len(batches)
        return {k: immutable(g / normalization) for k, g in result.items()}

    def collect_features(self, task, weights):
        buffers = {}
        ntokens = {}
        def accumulate(tower, x, end=None):
            seen = {}
            completed = self.model.tail(x, tower, weights, collect=seen, end=end)
            completed.sync()
            for key, var in seen.items():
                b, l, width = var.shape
                matrix = var.permute(1, 0, 2).reshape(b*l, width).transpose(0, 1)
                buffers[key] = immutable(matrix if key not in buffers else buffers[key] + matrix)
                ntokens[key] = ntokens.get(key, 0) + b*l
        with jt.no_grad():
            for ix in self.batches('train', task):
                accumulate('v', self.features['train'][jt.array(ix.astype(np.int32))])
            words, end = self.text_domain(task)
            accumulate('t', words, end)
            return {k: immutable(v / ntokens[k]) for k, v in buffers.items()}

    def train(self):
        weights = self.model.weights.copy()
        basis = {}
        for key in self.keys:
            basis[key] = immutable(protected_pretrained_basis(weights[key], 0.85 if key[0] == 'v' else 0.20))
        self.log('Pretrained protection initialized')
        initial_cache=self.recovery/'initial.npz' if self.recovery else None
        if initial_cache is not None and initial_cache.exists():
            with np.load(initial_cache,allow_pickle=False) as saved:
                scores=saved['scores']
                rows=json.loads(str(saved['metrics']))
            self.log('Reused initial logits from this run with the same original weights and inputs')
        else:
            scores, rows = self.evaluate(weights)
            if initial_cache is not None:
                save_factors(initial_cache,dict(scores=scores,metrics=np.array(json.dumps(rows))))
        evidence = {}
        self.store_scores(evidence, 'initial_logits', scores)
        record = dict(framework='jittor', version=jt.__version__, first=self.args.first, last=11,
                      rank=self.args.rank, batch=self.args.batch, epochs=2, max_lr=0.001,
                      projections=len(self.keys), trainable_b_parameters=sum(self.args.rank*w.shape[0] for w in weights.values()),
                      stage_evaluations=[rows], task_stats=[])
        record['stable_tail'] = self.args.stable_tail
        record['precision'] = self.precision
        self.log(f'Initial evaluation {rows}')
        factors = {}
        start_task=0
        elapsed_previous=0.0
        if self.args.resume_after_task0:
            if self.recovery is None:
                raise ValueError('Full double-precision training is required to resume')
            record=json.loads((self.out/'logs.json').read_text(encoding='utf-8'))
            if len(record['task_stats'])!=1 or record['rank']!=self.args.rank or record['precision']!=self.precision:
                raise ValueError('Incompatible first-task checkpoint')
            with np.load(self.out/'eval.npz',allow_pickle=False) as previous:
                evidence={name:previous[name] for name in previous.files}
            with np.load(self.out/'task0_factors.npz',allow_pickle=False) as checkpoint:
                factors={name:checkpoint[name] for name in checkpoint.files}
            for k in self.keys:
                stem='task0_'+key_name(k)
                a,b0,b1=(jt.array(factors[stem+suffix]).stop_grad() for suffix in ('.A','.B0','.B1'))
                d0=product(a,b0).transpose(0,1)*(1/a.shape[1])
                d1=product(a,b1).transpose(0,1)*(1/a.shape[1])
                weights[k]=immutable((weights[k]-d0)+d1)
            digest=hashlib.sha256()
            for k in self.keys:
                digest.update(np.ascontiguousarray(weights[k].numpy()).data)
            signature=digest.hexdigest()[:24]
            memory_path=self.recovery/f'protected-after-0-{signature}.npz'
            if memory_path.exists():
                with np.load(memory_path,allow_pickle=False) as saved:
                    basis={k:immutable(jt.array(saved[key_name(k)])) for k in self.keys}
            else:
                mem=self.collect_features(0,weights)
                for k in self.keys:
                    group=(k[0],k[1],'o' if k[2]=='o' else 'qkv')
                    basis[k]=update_basis(basis[k],mem[group])
                del mem
                save_factors(memory_path,{key_name(k):v.numpy() for k,v in basis.items()})
            if any(basis[k].shape[1]!=record['task_stats'][0]['rank_after'][key_name(k)] or
                   not np.isfinite(basis[k].numpy()).all() for k in self.keys):
                raise ValueError('Rebuilt first-task protection differs from its original record')
            self.log(f'Restored all 96 merged projections and verified 96 protected basis ranks; merged weight fingerprint {signature}')
            elapsed_previous=record['task_stats'][0]['elapsed_s']
            start_task=1
        else:
            dump_json(self.out / 'logs.json', record)
        for task in range(start_task,2):
            task_start = time.perf_counter()
            t = f'task{task}_'
            grads = self.gradient_estimate(task, weights)
            adapters, base, optimizers = {}, {}, {}
            evidence_step = {}
            for k in self.keys:
                if self.args.stable_tail:
                    def report_svd(relative_error):
                        self.log(f'Task {task} {key_name(k)}: GESDD did not converge; GESVD relative reconstruction error {relative_error:.6g}')
                    try:
                        a=StableAdapter(grads[k],basis[k],self.args.rank,report_svd)
                    except (np.linalg.LinAlgError,FloatingPointError) as error:
                        raise RuntimeError(f'Task {task}, projection {key_name(k)}') from error
                else:
                    a=KeepAdapter(grads[k],basis[k],self.args.rank)
                base[k] = immutable(weights[k] - a.delta())
                adapters[k] = a
                factors[t+key_name(k)+'.A'] = a.a.numpy().copy()
                factors[t+key_name(k)+'.B0'] = a.b.numpy().copy()
                optimizers[k] = AdamW(a.b)
                evidence_step[key_name(k)] = dict(grad_norm=frobenius(grads[k]),
                                                   residual_norm=frobenius(a.residual),
                                                   init_delta_norm=frobenius(a.delta()))
                if self.args.stable_tail:
                    evidence_step[key_name(k)]['numerical_rank_at_r'] = a.effective
            del grads
            self.log(f'Domain {task} adapters initialized')
            batches = self.batches('train', task)
            losses = []
            for epoch in range(2):
                for ix in batches:
                    self.wait_if_paused()
                    loss = self.loss(ix, task, base, adapters)
                    db = jt.grad(loss, [adapters[k].b for k in self.keys])
                    jt.sync_all()
                    lr, beta1 = one_cycle(len(losses), 2*len(batches), 0.001)
                    losses.append(float(loss.item()))
                    for k, grad in zip(self.keys, db):
                        adapters[k].b = optimizers[k].step(adapters[k].b, grad.detach().stop_grad(), lr, beta1)
                    self.log(f'Domain {task}, step {len(losses)} loss {losses[-1]:.8f}')
            old = weights
            weights = {k: immutable(base[k] + a.delta()) for k, a in adapters.items()}
            for k in self.keys:
                evidence_step[key_name(k)]['merged_update_norm'] = frobenius(weights[k]-old[k])
                factors[t+key_name(k)+'.B1'] = adapters[k].b.numpy().copy()
            del old, base, adapters, optimizers, db
            if task == 0 and len(self.ids) > 8:
                save_factors(self.out / 'task0_factors.npz', factors)
            logits, metrics = self.evaluate(weights)
            self.store_scores(evidence, t+'logits', logits)
            evidence[t+'losses'] = np.asarray(losses, dtype=np.float64)
            self.log(f'Domain {task} evaluation {metrics}')
            mem = self.collect_features(task, weights)
            before = {key_name(k): basis[k].shape[1] for k in self.keys}
            for k in self.keys:
                group = (k[0], k[1], 'o' if k[2]=='o' else 'qkv')
                basis[k] = update_basis(basis[k], mem[group])
            del mem
            after = {key_name(k): basis[k].shape[1] for k in self.keys}
            record['task_stats'].append(dict(task=task, rank_before=before, rank_after=after, projection_stats=evidence_step,
                                             losses=losses, first_loss=losses[0], last_loss=losses[-1],
                                             elapsed_s=time.perf_counter()-task_start))
            record['stage_evaluations'].append(metrics)
            self.log(f'Domain {task} protected subspaces updated')
            dump_json(self.out / 'logs.json', record)
            np.savez_compressed(self.out / 'eval.npz', **evidence)
        save_factors(self.out / 'factors.npz', factors)
        record['elapsed_seconds'] = time.perf_counter() - self.started + elapsed_previous
        record['task_elapsed_total_s'] = sum(row['elapsed_s'] for row in record['task_stats'])
        record['elapsed_scope'] = ('original first-task elapsed_s plus restarted process from its initial embedding setup'
                                   if self.args.resume_after_task0 else 'whole training process from its initial embedding setup')
        dump_json(self.out / 'logs.json', record)
        self.log('Merged checkpoint saved')

    def test(self):
        weights = self.model.weights.copy()
        with np.load(self.out / 'factors.npz', allow_pickle=False) as disk, jt.no_grad():
            for task in range(2):
                for k in self.keys:
                    name = f'task{task}_' + key_name(k)
                    a, b0, b1 = (jt.array(disk[name+suffix]).stop_grad() for suffix in ('.A','.B0','.B1'))
                    d0 = product(a,b0).transpose(0,1) * (1 / a.shape[1])
                    d1 = product(a,b1).transpose(0,1) * (1 / a.shape[1])
                    weights[k] = immutable((weights[k]-d0)+d1)
                if task==0 and getattr(self.args,'verify_first_task',False):
                    scores, rows=self.evaluate(weights)
                    with np.load(self.out/'eval.npz',allow_pickle=False) as original:
                        stage0_diff=float(np.max(np.abs(scores-original['task0_logits'])))
                    np.save(self.out/'reload_task0_logits.npy',scores)
                    dump_json(self.out/'test_task0.json',dict(stage_evaluation=rows,reload_max_abs=stage0_diff))
                    self.log(f'First task reload max logit difference {stage0_diff:.9g}')
                    if not np.isfinite(stage0_diff) or stage0_diff>0.001:
                        raise RuntimeError('Reloaded task-0 factors fail the test')
        scores, rows = self.evaluate(weights)
        with np.load(self.out / 'eval.npz', allow_pickle=False) as disk:
            diff = float(abs(disk['task1_logits'] - scores).max())
        np.save(self.out / 'reload_logits.npy', scores)
        dump_json(self.out / 'test.json', dict(stage_evaluation=rows, reload_max_abs=diff))
        self.log(f'Reload test {rows}; max logits discrepancy {diff:.9g}')
        if not np.isfinite(diff) or diff > 0.001:
            raise RuntimeError('Reloaded logits differ from the saved training evaluation')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=['train', 'test'])
    cli.add_argument('--first', type=int, default=0, choices=range(12))
    cli.add_argument('--batch', type=int, default=4)
    cli.add_argument('--rank', type=int, default=16)
    cli.add_argument('--stable-tail', action='store_true')
    cli.add_argument('--resume-after-task0', action='store_true')
    cli.add_argument('--verify-first-task', action='store_true')
    cli.add_argument('--precision', choices=['float32','float64'], default='float32')
    cli.add_argument('--weights', type=Path, default=ROOT/'data/clip_weights.npz')
    cli.add_argument('--inputs', type=Path, default=ROOT/'data/multilayer/inputs.npz')
    cli.add_argument('--out', type=Path, default=ROOT/'results/multilayer/jittor')
    args = cli.parse_args()
    if args.precision=='float64' and not args.stable_tail:
        cli.error('Use --stable-tail in the double-precision experiment')
    driver = Run(args)
    getattr(driver, args.mode)()


if __name__ == '__main__':
    main()

