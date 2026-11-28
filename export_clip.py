"""Convert the official OpenAI CLIP TorchScript weights to a portable NumPy archive."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--output", type=Path, default=Path("data/clip_weights.npz"))
    args = cli.parse_args()
    state = torch.jit.load(str(args.checkpoint), map_location="cpu").state_dict()
    arrays = {name: value.detach().cpu().numpy() for name, value in state.items()}
    if arrays["visual.conv1.weight"].shape != (768, 3, 16, 16):
        raise ValueError("This experiment requires CLIP ViT-B/16.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, args.output)
    print(f"Exported {len(arrays)} tensors to {args.output}", flush=True)


if __name__ == "__main__":
    main()
