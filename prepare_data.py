"""Create a fixed two-domain KeepLoRA v1 mini benchmark from original datasets and CLIP."""
import argparse
import hashlib
import importlib.util
import json
import pickle
import struct
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


PROJECT = Path(__file__).resolve().parent
SOURCE_SHA256 = {
    "meta": "a5d4786345c961390f865e93b434dbd5c6904ce880667e0cb888c97d449f28b9",
    "train": "735e79b04f092ca3d2e6d07f368c0a7d70d48c48d28865950cc24454cf45129b",
    "test": "4b67687d9933c4db8f0831104447f15b93774f4f464bd0516f0f0f2ac83b7864",
    "weights": "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f",
}


def check_file(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Input differs from official benchmark file: {path}")


def source_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_idx(path):
    with path.open("rb") as f:
        magic = f.read(4)
        if magic[:3] != b"\0\0\x08":
            raise ValueError(f"Expected unsigned-byte IDX file: {path}")
        shape = struct.unpack(">" + "I" * magic[3], f.read(4 * magic[3]))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)


def pickle_data(path):
    with path.open("rb") as f:
        return pickle.load(f, encoding="bytes")


def normalized_images(images):
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    result = []
    for item in images:
        image = Image.fromarray(item).convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        result.append(((pixels - mean) / std).transpose(2, 0, 1))
    return np.stack(result)


def select_samples(labels, rng, per_class):
    indices = np.concatenate([rng.choice(np.flatnonzero(labels == c), per_class, replace=False)
                              for c in range(4)])
    rng.shuffle(indices)
    return indices


def load_split(cifar, mnist, split, per_class, rng):
    record = pickle_data(cifar / split)
    cifar_images = record[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    cifar_y = np.array(record[b"fine_labels"])
    key = "train" if split == "train" else "t10k"
    mnist_images = read_idx(mnist / (key + "-images-idx3-ubyte"))
    mnist_y = read_idx(mnist / (key + "-labels-idx1-ubyte")).astype(np.int64)
    images, labels, domains, source_ids = [], [], [], []
    for domain, (raw, target) in enumerate(((cifar_images, cifar_y), (mnist_images, mnist_y))):
        idx = select_samples(target, rng, per_class)
        images.append(normalized_images(raw[idx]))
        labels.append(target[idx] + domain * 4)
        domains.append(np.full(len(idx), domain, dtype=np.int64))
        source_ids.extend(idx.tolist())
    return np.concatenate(images), np.concatenate(labels), np.concatenate(domains), source_ids


def tokenize(tokenizer, prompts):
    result = torch.zeros(len(prompts), 77, dtype=torch.long)
    for i, prompt in enumerate(prompts):
        ids = ([tokenizer.encoder["<|startoftext|>"]] + tokenizer.encode(prompt)
               + [tokenizer.encoder["<|endoftext|>"]])
        result[i, :len(ids)] = torch.tensor(ids)
    return result


def cached_cls(visual, images):
    """Exact CLS path. Other output tokens cannot affect CLS after the last attention."""
    h = visual.conv1(images).flatten(2).transpose(1, 2)
    cls = visual.class_embedding.expand(h.shape[0], 1, -1)
    h = visual.ln_pre(torch.cat([cls, h], 1) + visual.positional_embedding).transpose(0, 1)
    blocks = visual.transformer.resblocks
    for block in blocks[:-1]:
        h = block(h)
    block = blocks[-1]
    normalized = block.ln_1(h)
    q, k, v = F.linear(normalized, block.attn.in_proj_weight, block.attn.in_proj_bias).chunk(3, -1)
    length, batch, width = h.shape
    heads = block.attn.num_heads
    def heads_first(t):
        return t.contiguous().view(length, batch * heads, width // heads).transpose(0, 1)
    pooled = F.scaled_dot_product_attention(heads_first(q), heads_first(k), heads_first(v))
    pooled = pooled.transpose(0, 1).contiguous().view(length, batch, width)
    cls_attn = pooled[0]
    residual = h[0]
    output = block.attn.out_proj(cls_attn) + residual
    output = output + block.mlp(block.ln_2(output))
    reference = F.normalize(visual.ln_post(output) @ visual.proj, dim=-1)
    return cls_attn, residual, reference, pooled


def prepare(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    args.out.mkdir(parents=True, exist_ok=True)
    for key, expected in SOURCE_SHA256.items():
        check_file(args.weights if key == "weights" else args.cifar / key, expected)
    rng = np.random.default_rng(42)
    labels = pickle_data(args.cifar / "meta")[b"fine_label_names"]
    names = [x.decode("ascii").replace("_", " ") for x in labels[:4]]
    digits = ["0 - zero", "1 - one", "2 - two", "3 - three"]
    prompts = [f"a photo of a {c}." for c in names] + [f'a photo of the number: "{c}".' for c in digits]
    clip_dir = args.mtil / "clip"
    tokenizer = source_module(clip_dir / "simple_tokenizer.py", "upstream_clip_tokenizer").SimpleTokenizer()
    tokens = tokenize(tokenizer, prompts)
    model_source = source_module(clip_dir / "model.py", "upstream_clip_model")
    checkpoint = torch.jit.load(str(args.weights), map_location="cpu").state_dict()
    model = model_source.build_model(checkpoint).float().eval()
    del checkpoint
    fixture, inputs, selected = {}, {"tokens": tokens.numpy()}, {}
    with torch.inference_mode():
        fixture["text_features"] = F.normalize(model.encode_text(tokens), dim=-1).numpy()
        fixture["logit_scale"] = model.logit_scale.exp().numpy()
        visual = model.visual
        last = visual.transformer.resblocks[-1]
        weights = {"weight": last.attn.out_proj.weight, "bias": last.attn.out_proj.bias,
                   "ln2_w": last.ln_2.weight, "ln2_b": last.ln_2.bias,
                   "fc_w": last.mlp.c_fc.weight, "fc_b": last.mlp.c_fc.bias,
                   "proj_w": last.mlp.c_proj.weight, "proj_b": last.mlp.c_proj.bias,
                   "lnpost_w": visual.ln_post.weight, "lnpost_b": visual.ln_post.bias,
                   "visual_proj": visual.proj}
        fixture.update({name: value.numpy() for name, value in weights.items()})
        for split in ["train", "test"]:
            images, y, task, selected[split] = load_split(args.cifar, args.mnist, split, args.per_class, rng)
            inputs["images_" + split] = images
            inputs["y_" + split] = fixture["y_" + split] = y
            inputs["task_" + split] = fixture["task_" + split] = task
            features, residuals, embeddings = [], [], []
            accumulators = {}
            for start in range(0, len(y), args.batch):
                end = start + args.batch
                batch = torch.from_numpy(images[start:end])
                feat, res, embed, all_tokens = cached_cls(visual, batch)
                if start == 0:
                    complete = F.normalize(model.encode_image(batch[:1]), dim=-1)
                    error = (complete - embed[:1]).abs().max().item()
                    if error > 0.0001:
                        raise RuntimeError(f"Frozen CLS cache differs from original full forward: {error}")
                features.append(feat.numpy())
                residuals.append(res.numpy())
                embeddings.append(embed.numpy())
                if split == "train":
                    # Match v1 KeepLoRA.accumulate_features on equal-sized batches.
                    domain = int(task[start])
                    if np.any(task[start:end] != domain):
                        raise ValueError("Feature accumulation batches may not straddle domains.")
                    flattened = all_tokens.reshape(-1, feat.shape[1]).T
                    seen, matrix = accumulators.get(domain, (0, torch.zeros_like(flattened)))
                    count = flattened.shape[1]
                    accumulators[domain] = (seen + count, (seen * matrix + flattened) / (seen + count))
                print(f"{split} {min(end, len(y))}/{len(y)}", flush=True)
            fixture["x_" + split] = np.concatenate(features)
            fixture["res_" + split] = np.concatenate(residuals)
            inputs["reference_image_features_" + split] = np.concatenate(embeddings)
            for domain, (_, matrix) in accumulators.items():
                fixture[f"mem{domain}"] = matrix.numpy()
    np.savez_compressed(args.out / "fixture.npz", **fixture)
    np.savez_compressed(args.out / "inputs.npz", **inputs)
    metadata = {"domains": ["CIFAR-100", "MNIST"], "prompts": prompts, "classes": names + digits,
                "seed": 42, "per_class_per_split": args.per_class, "batch": args.batch,
                "selected_dataset_row_ids_per_split": selected, "torch_version": torch.__version__,
                "weights_sha256": SOURCE_SHA256["weights"]}
    (args.out / "samples.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "cifar", "mnist"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--mtil", type=Path, default=PROJECT / "upstream" / "MTIL")
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    p.add_argument("--per-class", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if args.per_class < 1 or args.batch < 1 or (4 * args.per_class) % args.batch != 0:
        p.error("Each domain must yield complete equal-sized minibatches.")
    prepare(args)
