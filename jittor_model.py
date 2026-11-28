"""KeepLoRA in the last visual attention output projection of CLIP ViT-B/16."""
import math
import jittor as jt
from jittor import nn
import numpy as np


class VisualTail:
    """The frozen final CLIP MLP, image projection and task-specific text scores."""

    def __init__(self, arrays):
        self.values = {}
        for key in ("bias", "ln2_w", "ln2_b", "fc_w", "fc_b", "proj_w", "proj_b",
                    "lnpost_w", "lnpost_b", "visual_proj", "logit_scale", "text_features"):
            self.values[key] = jt.array(np.asarray(arrays[key], dtype=np.float32)).stop_grad()

    def logits(self, attention, residual, weight, adapter=None):
        p = self.values
        output = nn.linear(attention, weight, p["bias"])
        if adapter is not None:
            output = output + adapter(attention)
        hidden = residual + output
        h = nn.layer_norm(hidden, [hidden.shape[-1]], p["ln2_w"], p["ln2_b"], eps=1e-5)
        h = nn.linear(h, p["fc_w"], p["fc_b"])
        h = h * jt.sigmoid(1.702 * h)
        hidden = hidden + nn.linear(h, p["proj_w"], p["proj_b"])
        hidden = nn.layer_norm(hidden, [hidden.shape[-1]], p["lnpost_w"], p["lnpost_b"], eps=1e-5)
        image = hidden @ p["visual_proj"]
        image = image / jt.sqrt((image * image).sum(dim=-1, keepdims=True))
        return (p["logit_scale"] * image) @ p["text_features"].transpose(0, 1)


def protected_pretrained_basis(weight, threshold=0.85):
    """Use the original v1 strict cumulative-energy rule on the stored weight."""
    u, singular, _ = jt.linalg.svd(weight)
    energy = np.square(singular.numpy())
    rank = max(1, int(np.sum(np.cumsum(energy / energy.sum()) < threshold)))
    return u[:, :rank].detach().stop_grad()


def extend_basis(basis, feature_matrix, threshold=0.99):
    residual = feature_matrix - (basis @ basis.transpose(0, 1)) @ feature_matrix
    _, raw_s, _ = jt.linalg.svd(feature_matrix)
    u, rem_s, _ = jt.linalg.svd(residual)
    raw_energy = np.square(raw_s.numpy()).sum()
    if raw_energy == 0:
        return basis
    remaining = np.square(rem_s.numpy())
    fraction = (raw_energy - remaining.sum()) / raw_energy
    count = 0
    for energy in remaining:
        if fraction >= threshold:
            break
        fraction += energy / raw_energy
        count += 1
    count = min(count, basis.shape[0] - basis.shape[1])
    if count == 0:
        return basis
    return jt.concat((basis, u[:, :count]), dim=1).detach().stop_grad()


class KeepAdapter:
    def __init__(self, grad_weight, basis, rank):
        grad = grad_weight.transpose(0, 1)
        self.residual = (grad - (basis @ basis.transpose(0, 1)) @ grad).detach().stop_grad()
        # The minibatch experiment has fewer calibration examples than 4*rank.
        # Exact thin SVD gives the top-r factors without randomized sketches.
        u, singular, vh = jt.linalg.svd(self.residual)
        a = u[:, :rank]
        b = vh[:rank, :] * singular[:rank].reshape(rank, 1)
        # U and V can be negated in pairs. Use a consistent sign for diagnostics.
        host_a = a.numpy()
        signs = np.sign(host_a[np.abs(host_a).argmax(axis=0), np.arange(rank)])
        signs[signs == 0] = 1
        sign = jt.array(signs.astype(np.float32)).stop_grad()
        self.a = (a * sign).detach().stop_grad()
        self.b = (b * sign.reshape(rank, 1)).detach().start_grad()
        self.scale = 1.0 / rank

    def __call__(self, x):
        return ((x @ self.a) @ self.b) * self.scale

    def delta(self):
        return (self.a @ self.b).transpose(0, 1) * self.scale


def one_cycle(step, total, max_lr):
    """Default two cosine phases from OneCycleLR, including momentum cycling."""
    split = 0.3 * total - 1
    start_lr = max_lr / 25
    final_lr = start_lr / 10000
    if step <= split:
        pct = step / split
        lr_from, lr_to, beta_from, beta_to = start_lr, max_lr, 0.95, 0.85
    else:
        pct = (step - split) / (total - 1 - split)
        lr_from, lr_to, beta_from, beta_to = max_lr, final_lr, 0.85, 0.95
    cosine = (1 + math.cos(math.pi * pct)) / 2
    return lr_to + (lr_from - lr_to) * cosine, beta_to + (beta_from - beta_to) * cosine


class AdamW:
    """One B matrix, decoupled weight decay and a per-step first moment coefficient."""

    def __init__(self, parameter):
        self.m = jt.zeros_like(parameter).stop_grad()
        self.v = jt.zeros_like(parameter).stop_grad()
        self.t = 0

    def step(self, parameter, grad, lr, beta1):
        self.t += 1
        beta2, decay, eps = 0.999, 0.01, 1e-8
        with jt.no_grad():
            self.m = (self.m + (grad - self.m) * (1.0 - beta1)).detach()
            self.v = (self.v * beta2 + (grad * grad) * (1 - beta2)).detach()
            denominator = jt.sqrt(self.v) / math.sqrt(1 - beta2 ** self.t) + eps
            updated = parameter * (1 - lr * decay) - (lr / (1 - beta1 ** self.t)) * self.m / denominator
            updated.sync()
        return updated.detach().start_grad()
