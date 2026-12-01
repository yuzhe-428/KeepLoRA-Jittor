"""Cross-evaluate the native Aircraft checkpoint in PyTorch, keeping independent training intact."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

AIR = Path(__file__).resolve().parent
PROJ = AIR.parents[2]
sys.path[:0] = [str(AIR), str(PROJ / 'experiments/multilayer'), str(PROJ)]
from full_pair import check_source, exclusive, score_batches, validate_tokens
from paired_torch_train import TorchStage
from train_stage import atomic_json, sha


def distance(left, right):
    d = np.abs(left - right)
    return dict(agreement=int(np.sum(left.argmax(1) == right.argmax(1))), max_abs=float(d.max()),
                mean_abs=float(d.mean()), max_abs_row_p50=float(np.median(d.max(1))))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "aircraft-data", "base-weights"):
        parser.add_argument("--" + key, required=True, type=Path)
    paths = parser.parse_args()
    FIRST = paths.work.resolve()
    NATIVE = INIT = FIRST / "01-Aircraft"
    COMPARE = FIRST / "compare"
    COMPARE.mkdir(parents=True, exist_ok=True)
    if torch.cuda.device_count() != 1:
        raise ValueError('Select one visible CUDA device.')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    dest = COMPARE / 'same_weights'
    dest.mkdir(exist_ok=True)
    args = SimpleNamespace(jittor=INIT, stage=INIT, data=paths.aircraft_data,
                           weights=paths.base_weights, project=PROJ,
                           out=dest, smoke=False, test_chunk=64)
    m, names, _ = check_source(args)
    tokens = validate_tokens(args, m, names)
    torch.manual_seed(m['seed'])
    native_test = np.load(COMPARE / 'jittor_test.npz', allow_pickle=False)
    independent_test = np.load(FIRST / 'torch/torch_test.npz', allow_pickle=False)
    results = {}
    weights = dict(base=sha(args.weights), init=sha(INIT / 'initial.npz'), train=sha(NATIVE / 'training.npz'),
                   merged=sha(NATIVE / 'merged_attention.npz'), code=sha(Path(__file__)))
    if weights['base'] != json.loads((FIRST / 'torch/input.json').read_text())['profile']['base_pt_sha256']:
        raise ValueError('Base differs from independently trained model.')
    engine = TorchStage(args, m, tokens)
    engine.clip.cuda()
    engine.tokens = engine.tokens.cuda()
    natively_scored = native_test['logits']
    independently_scored = independent_test['logits']
    jt_pred = natively_scored.argmax(1)
    torch_pred = independently_scored.argmax(1)
    with np.load(NATIVE / 'merged_attention.npz', allow_pickle=False) as merged, np.load(NATIVE / 'training.npz', allow_pickle=False) as train, torch.no_grad():
        if set(engine.mods) != set(merged.files) or len(engine.mods) != 96:
            raise ValueError('Incomplete attention weights.')
        for name in ('native_adapters', 'native_merged'):
            for k, p in engine.mods.items():
                if name == 'native_adapters':
                    p.adapter.lora_A = p.adapter.lora_A.cuda()
                    p.adapter.lora_B.copy_(torch.from_numpy(train[k + '.B']))
                    p.active = True
                else:
                    p.weight.copy_(torch.from_numpy(merged[k]))
                    p.active = False
            words = torch.cat([engine.encode_text_chunk(g) for g in engine.text_groups()])
            def predict(images):
                parts = []
                for batch in torch.from_numpy(images).split(m['micro']):
                    vision = F.normalize(engine.clip.encode_image(batch.cuda()), dim=-1)
                    parts.append(((engine.clip.logit_scale.exp() * vision) @ words.T).cpu().numpy())
                return np.concatenate(parts)
            signature = hashlib.sha256(json.dumps([name, weights], sort_keys=True).encode()).hexdigest()
            scores = score_batches(args, m, signature, name, predict)
            with np.load(dest / (name + '_test.npz'), allow_pickle=False) as test:
                for field in ('ids', 'targets', 'pixel_sha256'):
                    if not all(np.array_equal(test[field], source[field]) for source in (native_test, independent_test)):
                        raise ValueError('Mismatch in ' + field)
            pred = scores.argmax(1)
            flipped = np.flatnonzero(jt_pred != torch_pred)
            results[name] = dict(torch_with_native_weights_vs_jittor=distance(scores, natively_scored),
                                 torch_with_native_weights_vs_independent_torch=distance(scores, independently_scored),
                                 correct=int(np.sum(pred == native_test['targets'])),
                                 flipped_rows=len(flipped), flipped_rows_match_jittor=int(np.sum(pred[flipped] == jt_pred[flipped])),
                                 flipped_rows_match_independent_torch=int(np.sum(pred[flipped] == torch_pred[flipped])))
            print(name, results[name], flush=True)
            atomic_json(COMPARE / 'same_weights.json', dict(images=len(scores), weights=weights, comparisons=results, complete=len(results) == 2))


if __name__ == '__main__':
    main()

