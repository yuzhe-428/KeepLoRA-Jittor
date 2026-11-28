"""KeepLoRA on every selected CLIP vision/text attention projection, in Jittor."""
from pathlib import Path
import sys

import jittor as jt
from jittor import nn
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from frozen_clip import FrozenCLIP, unit_rows


def product(a, b, transpose_right=False):
    if str(a.dtype) == 'float64':
        from jittor_double_blas import mm
        return mm(a,b,False,transpose_right)
    return a @ (b.transpose(0,1) if transpose_right else b)


def layer_linear(x, w, b):
    if str(x.dtype) == 'float64':
        from jittor_double_blas import linear
        return linear(x,w,b)
    return nn.linear(x,w,b)


def batch_product(a, b, transpose_right=False):
    if str(a.dtype) == 'float64':
        from jittor_double_blas import mm
        return mm(a,b,False,transpose_right)
    return nn.bmm(a, b.transpose(1,2) if transpose_right else b)


class DualTower(FrozenCLIP):
    """Native CLIP forward, with independently replaceable Q/K/V/O matrices."""

    def __init__(self, checkpoint, first, precision='float32'):
        super().__init__(checkpoint)
        self.precision = precision
        if precision=='float64' and first !=0:
            raise ValueError('The double-precision experiment covers all attention layers')
        self.first = first
        self.weights = {}
        self.end = None
        self.causal_mask = jt.array(np.triu(np.full((77, 77), -np.inf, dtype=precision), 1)).stop_grad()
        for tower in ('v', 't'):
            for layer in range(first, 12):
                stem = self.prefix(tower, layer)
                qkv = self.weight(stem + '.attn.in_proj_weight')
                width = qkv.shape[1]
                for i, part in enumerate('qkv'):
                    key = (tower, layer, part)
                    self.weights[key] = qkv[i*width:(i+1)*width].detach().stop_grad()
                self.weights[tower, layer, 'o'] = self.weight(stem + '.attn.out_proj.weight')

    def weight(self, name):
        if name not in self.params:
            self.params[name] = jt.array(self.archive[name].astype(self.precision)).stop_grad()
        return self.params[name]

    def linear(self, x, name, weight=None):
        w = self.weight(name+'.weight') if weight is None else weight
        return layer_linear(x,w,self.weight(name+'.bias'))

    @staticmethod
    def prefix(tower, layer):
        return ('visual.' if tower == 'v' else '') + f'transformer.resblocks.{layer}'

    def prepare(self, inputs, tower):
        if tower == 'v':
            if self.precision=='float64':
                from jittor_double_blas import linear
                b, channels, h, w = inputs.shape
                kernel = self.weight('visual.conv1.weight')
                d = kernel.shape[0]
                patches = inputs.float64().reshape(b,channels,h//16,16,w//16,16)
                patches = patches.permute(0,2,4,1,3,5).reshape(b,-1,channels*16*16)
                p = linear(patches,kernel.reshape(d,-1))
            else:
                p = nn.conv2d(inputs, self.weight('visual.conv1.weight'), stride=16)
                b, d, h, w = p.shape
                p = p.reshape(b, d, h*w).permute(0, 2, 1)
            c = self.weight('visual.class_embedding').reshape(1, 1, d).broadcast((b, 1, d))
            x = self.norm(jt.concat([c, p], dim=1) + self.weight('visual.positional_embedding'), 'visual.ln_pre')
        else:
            x = self.weight('token_embedding.weight')[inputs] + self.weight('positional_embedding')
        for i in range(self.first):
            stem = self.prefix(tower, i)
            x = self.finish_block(x, self.attended(x, stem, tower == 't'), stem)
        return x.detach().stop_grad()

    def block(self, x, tower, layer, weights, adapters, collect):
        stem = self.prefix(tower, layer)
        normed = self.norm(x, stem + '.ln_1')
        b, n, width = normed.shape
        h = width // 64
        bias = self.weight(stem + '.attn.in_proj_bias')
        heads = []
        for i, part in enumerate('qkv'):
            key = (tower, layer, part)
            new = layer_linear(normed, weights[key], bias[i*width:(i+1)*width])
            if adapters is not None:
                new = new + adapters[key](normed.reshape(-1, width)).reshape(b, n, width)
            heads.append(new.reshape(b, n, h, 64).permute(0, 2, 1, 3).reshape(b*h, n, 64))
        q, k, v = heads
        scores = batch_product(q * (64 ** -0.5), k, True)
        if tower == 't':
            scores = scores + self.causal_mask[:n, :n]
        mixed = batch_product(nn.softmax(scores, dim=-1), v)
        mixed = mixed.reshape(b, h, n, 64).permute(0, 2, 1, 3).reshape(b, n, width)
        if collect is not None:
            collect[(tower, layer, 'qkv')] = normed
            collect[(tower, layer, 'o')] = mixed
        key = (tower, layer, 'o')
        projection = layer_linear(mixed, weights[key], self.weight(stem + '.attn.out_proj.bias'))
        if adapters is not None:
            projection = projection + adapters[key](mixed.reshape(-1, width)).reshape(b, n, width)
        x = x + projection
        hidden = self.linear(self.norm(x, stem + '.ln_2'), stem + '.mlp.c_fc')
        hidden = hidden * jt.sigmoid(1.702 * hidden)
        return x + self.linear(hidden, stem + '.mlp.c_proj')

    def tail(self, x, tower, weights, adapters=None, collect=None, end=None):
        if tower == 't' and collect is None and getattr(self, 'trim_text', False):
            x = x[:, :int(np.max(end)) + 1]
        for layer in range(self.first, 12):
            x = self.block(x, tower, layer, weights, adapters, collect)
        if tower == 'v':
            return unit_rows(product(self.norm(x[:, 0, :], 'visual.ln_post'),self.weight('visual.proj')))
        pooled = self.norm(x, 'ln_final')[jt.arange(x.shape[0]), jt.array(end.astype(np.int32))]
        return unit_rows(product(pooled,self.weight('text_projection')))

    def scores(self, vision, text, end, weights, adapters=None):
        image = self.tail(vision, 'v', weights, adapters)
        words = self.tail(text, 't', weights, adapters, end=end)
        return product(self.weight('logit_scale').exp()*image, words, True)

