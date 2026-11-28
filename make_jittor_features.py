"""Create the two-domain training input with native Jittor encoders from image tensors."""
import argparse
import json
from pathlib import Path
import time

import jittor as jt
import numpy as np
from frozen_clip import FrozenCLIP, unit_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("data/clip_weights.npz"))
    parser.add_argument("--inputs", type=Path, default=Path("data/inputs.npz"))
    parser.add_argument("--output", type=Path, default=Path("data/jittor_fixture.npz"))
    parser.add_argument("--batch", type=int, default=8)
    opts = parser.parse_args()
    inputs = np.load(opts.inputs)
    clip = FrozenCLIP(opts.weights)
    last = "visual.transformer.resblocks.11."
    names = {
        "weight": last + "attn.out_proj.weight", "bias": last + "attn.out_proj.bias",
        "ln2_w": last + "ln_2.weight", "ln2_b": last + "ln_2.bias",
        "fc_w": last + "mlp.c_fc.weight", "fc_b": last + "mlp.c_fc.bias",
        "proj_w": last + "mlp.c_proj.weight", "proj_b": last + "mlp.c_proj.bias",
        "lnpost_w": "visual.ln_post.weight", "lnpost_b": "visual.ln_post.bias",
        "visual_proj": "visual.proj",
    }
    data = {n: clip.archive[p].astype(np.float32) for n, p in names.items()}
    data["logit_scale"] = np.exp(clip.archive["logit_scale"].astype(np.float32))
    rows = {}
    started = time.perf_counter()
    with jt.no_grad():
        data["text_features"] = unit_rows(clip.encode_text(inputs["tokens"])).numpy()
        for split in ("train", "test"):
            images = inputs["images_" + split]
            domains = inputs["task_" + split]
            projected, residuals, embeds = [], [], []
            data["y_" + split] = inputs["y_" + split]
            data["task_" + split] = domains
            for start in range(0, len(domains), opts.batch):
                batch_domains = domains[start:start + opts.batch]
                if len(batch_domains) != opts.batch or np.any(batch_domains != batch_domains[0]):
                    raise ValueError("Choose a batch size that divides each domain exactly.")
                image, residual, attended = clip.encode_image(
                    jt.array(images[start:start + opts.batch]), return_inputs=True)
                features = attended.numpy()
                projected.append(features[:, 0, :].copy())
                residuals.append(residual.numpy())
                embeds.append(unit_rows(image).numpy())
                if split == "train":
                    # Upstream accumulates a position-wise mean of transposed (token,batch,channel) batches.
                    block = features.transpose(1, 0, 2).reshape(-1, features.shape[-1]).T
                    key = "mem" + str(int(batch_domains[0]))
                    seen = rows.get(key, 0)
                    if not seen:
                        data[key] = np.zeros_like(block)
                    data[key] = (seen * data[key] + block) / (seen + block.shape[1])
                    rows[key] = seen + block.shape[1]
                print(f"{split}: {start + len(batch_domains)}/{len(images)}", flush=True)
            data["x_" + split] = np.concatenate(projected)
            data["res_" + split] = np.concatenate(residuals)
            data["embedding_" + split] = np.concatenate(embeds)
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(opts.output, **data)
    print(json.dumps({"seconds": time.perf_counter() - started, "output": str(opts.output)}), flush=True)


if __name__ == "__main__":
    main()
