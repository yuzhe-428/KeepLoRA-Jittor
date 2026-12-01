"""Export merged Jittor attention weights and the feature subspaces for the next domain."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from train_stage import Stage, PREVIOUS, HERE, atomic_json, atomic_npz, chunks, fixed, label, load_tokens, sha


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--project", type=Path, default=PREVIOUS)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--micro", type=int, default=2)
    args = cli.parse_args()
    if args.micro < 1:
        cli.error("micro must be positive")
    out = args.stage
    profile = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    stage_test = json.loads((out / "test.json").read_text(encoding="utf-8"))
    if stage_test["training_step"] != profile["steps_per_epoch"] * profile["epochs"]:
        raise ValueError("Expected completed first-domain training and reload evaluation")
    sys.path[:0] = [str(args.project / "experiments/multilayer"), str(args.project), str(HERE.parent/"计图训练内核")]
    import jittor as jt
    from jittor_model import protected_pretrained_basis
    from domain_memory import export_memory
    weights_path = args.project / "data/clip_weights.npz"
    if sha(weights_path) != profile["sha256"][weights_path.name]:
        raise ValueError("Base weights differ from those used in the stage")
    seed = profile["seed"]
    config = argparse.Namespace(out=out, data=args.data, weights=weights_path, device=args.device,
                                first=profile["first"], batch=profile["batch"], epochs=profile["epochs"],
                                text_chunk=profile["text_chunk"], micro=args.micro, seed=seed)
    train = list(zip(profile["image_ids_train"], profile["train_targets"]))
    test = list(zip(profile["image_ids_test"], profile["test_targets"]))
    names = (args.data / "variants.txt").read_text(encoding="utf-8").splitlines()
    ids, prompts = load_tokens(args.project, names)
    if prompts != profile["prompts"] or hashlib.sha256(ids.tobytes()).hexdigest() != profile["token_sha256"]:
        raise ValueError("Text inputs changed after training")
    stage = Stage(config, (train, test, ids, {}))
    base, adapters, _, _, _ = stage.restore(False)
    with jt.no_grad():
        merged = {k: fixed(base[k] + adapters[k].delta()) for k in stage.keys}
        export_memory(stage, merged,
                      lambda k, w: protected_pretrained_basis(w, .85 if k[0] == "v" else .2),
                      out, stage_test["training_step"], args.micro, "Aircraft")


if __name__ == "__main__":
    main()
