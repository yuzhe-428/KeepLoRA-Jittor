"""Frozen CLIP ViT-B/16 image and text encoders expressed in Jittor.

The final visual attention output projection can be replaced with the merged
KeepLoRA weight. The same function can also expose exactly its two CLS inputs.
"""

import numpy as np
import jittor as jt
from jittor import nn


class FrozenCLIP:
    def __init__(self, filename):
        self.archive = np.load(filename, allow_pickle=False)
        self.params = {}

    def weight(self, name):
        if name not in self.params:
            self.params[name] = jt.array(self.archive[name].astype(np.float32)).stop_grad()
        return self.params[name]

    def linear(self, x, name, weight=None):
        matrix = self.weight(name + ".weight") if weight is None else weight
        return nn.linear(x, matrix, self.weight(name + ".bias"))

    def norm(self, x, name):
        return nn.layer_norm(x, [x.shape[-1]], self.weight(name + ".weight"),
                             self.weight(name + ".bias"), eps=1e-5)

    def attended(self, x, prefix, causal):
        batch, length, width = x.shape
        heads = width // 64
        qkv = nn.linear(self.norm(x, prefix + ".ln_1"),
                        self.weight(prefix + ".attn.in_proj_weight"),
                        self.weight(prefix + ".attn.in_proj_bias"))
        q, k, v = [qkv[:, :, i * width:(i + 1) * width]
                   .reshape(batch, length, heads, 64).permute(0, 2, 1, 3)
                   .reshape(batch * heads, length, 64) for i in range(3)]
        scores = nn.bmm(q * (64 ** -0.5), k.transpose(1, 2))
        if causal:
            mask = np.triu(np.full((length, length), -np.inf, np.float32), k=1)
            scores = scores + jt.array(mask).stop_grad()
        mixed = nn.bmm(nn.softmax(scores, dim=-1), v)
        return mixed.reshape(batch, heads, length, 64).permute(0, 2, 1, 3).reshape(batch, length, width)

    def finish_block(self, x, mixed, prefix, output_weight=None):
        x = x + self.linear(mixed, prefix + ".attn.out_proj", output_weight)
        hidden = self.linear(self.norm(x, prefix + ".ln_2"), prefix + ".mlp.c_fc")
        hidden = hidden * jt.sigmoid(1.702 * hidden)
        return x + self.linear(hidden, prefix + ".mlp.c_proj")

    def encode_image(self, images, merged_weight=None, return_inputs=False):
        patches = nn.conv2d(images, self.weight("visual.conv1.weight"), stride=16)
        batch, width, rows, cols = patches.shape
        patches = patches.reshape(batch, width, rows * cols).permute(0, 2, 1)
        cls = self.weight("visual.class_embedding").reshape(1, 1, width).broadcast((batch, 1, width))
        x = jt.concat([cls, patches], dim=1) + self.weight("visual.positional_embedding")
        x = self.norm(x, "visual.ln_pre")
        for i in range(12):
            name = f"visual.transformer.resblocks.{i}"
            mixed = self.attended(x, name, False)
            if i == 11:
                residual, attention = x[:, 0, :], mixed[:, 0, :]
                cls_output = self.finish_block(residual, attention, name, merged_weight)
                embed = self.norm(cls_output, "visual.ln_post") @ self.weight("visual.proj")
                return (embed, residual, mixed) if return_inputs else embed
            x = self.finish_block(x, mixed, name)

    def encode_text(self, token_ids):
        ids = np.asarray(token_ids, dtype=np.int32)
        end = ids.argmax(axis=1).astype(np.int32)
        # Causal attention makes positions after the last EOT irrelevant to all returned features.
        length = int(end.max()) + 1
        x = self.weight("token_embedding.weight")[jt.array(ids[:, :length])]
        x = x + self.weight("positional_embedding")[:length]
        for i in range(12):
            name = f"transformer.resblocks.{i}"
            x = self.finish_block(x, self.attended(x, name, True), name)
        last = self.norm(x, "ln_final")[jt.arange(len(ids)), jt.array(end)]
        return last @ self.weight("text_projection")


def unit_rows(values):
    return values / jt.sqrt((values * values).sum(dim=-1, keepdims=True))
