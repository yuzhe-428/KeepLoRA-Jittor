"""Run the trained reference through the original complete v1 OpenAI CLIP model."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from prepare_data import source_module, check_file, SOURCE_SHA256


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("clip_checkpoint", type=Path)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    root = Path(__file__).resolve().parent
    check_file(args.clip_checkpoint, SOURCE_SHA256["weights"])
    torch.set_num_threads(args.threads)
    source = source_module(root / "upstream/MTIL/clip/model.py", "clip_v1")
    state = torch.jit.load(str(args.clip_checkpoint), map_location="cpu").state_dict()
    model = source.build_model(state).float().eval()
    with np.load(root/"data/inputs.npz") as inputs:
        pixels, tokens, domains, labels = [inputs[k] for k in ("images_test", "tokens", "task_test", "y_test")]
    with torch.inference_mode(), np.load(root/"torch_results/checkpoint.npz") as saved:
        model.visual.transformer.resblocks[-1].attn.out_proj.weight.copy_(torch.from_numpy(saved["weight"]))
        text = F.normalize(model.encode_text(torch.from_numpy(tokens)), dim=-1)
        all_scores = []
        for batch in np.array_split(pixels, 8):
            image = F.normalize(model.encode_image(torch.from_numpy(batch)), dim=-1)
            all_scores.append(((model.logit_scale.exp() * image) @ text.T).numpy())
    all_scores = np.concatenate(all_scores)
    with np.load(root/"torch_results/evidence.npz") as evidence:
        reference = evidence["task1_logits"]
    max_abs = float(np.max(np.abs(all_scores - reference)))
    summary = dict(n=len(labels), cached_vs_full_max_abs=max_abs, domains=[])
    for d in (0, 1):
        mask = domains == d
        relevant = slice(4*d, 4*d+4)
        pred = all_scores[mask, relevant].argmax(1)
        cached = reference[mask, relevant].argmax(1)
        summary["domains"].append(dict(n=int(mask.sum()),correct=int((pred == labels[mask]-4*d).sum()),
                                       agree=int((pred == cached).sum())))
    summary["passed"] = max_abs <= .005 and all(x["agree"] == x["n"] for x in summary["domains"])
    folder = root/"results"
    folder.mkdir(exist_ok=True)
    np.save(folder/"full_torch_logits.npy", all_scores)
    (folder/"full_torch.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

