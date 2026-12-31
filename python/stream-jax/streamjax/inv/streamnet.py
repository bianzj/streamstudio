"""Inference for the released 5 m STREAM-Net brightness-temperature residual ensembles."""
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax


def spatial_features(optical, simulated, mask):
    """Prepare a scene on the host, using native training filters and channel order.

    optical is [Blue, Green, Red, RedEdge, NIR] x H x W. simulated is in K.
    Whole-scene coordinates and filters require the same field of view as inference.
    """
    from scipy.ndimage import gaussian_filter, uniform_filter

    optical, simulated = (np.asarray(v, dtype=np.float32) for v in (optical, simulated))
    mask = np.asarray(mask, dtype=bool)
    if simulated.ndim != 2 or min(simulated.shape) < 2 or optical.shape != (5, *simulated.shape) or mask.shape != simulated.shape:
        raise ValueError("STREAM-Net requires five aligned optical bands, simulated BT and mask on a 2D grid")
    finite = np.isfinite(simulated)
    filled = np.where(finite, simulated, np.median(simulated[finite]) if finite.any() else 0.)
    blurred = gaussian_filter(filled, sigma=1.2)
    dy, dx = np.gradient(blurred)
    mean = uniform_filter(filled, size=5, mode="nearest")
    variance = uniform_filter(filled * filled, size=5, mode="nearest") - mean * mean
    red, nir = optical[2], optical[4]
    denominator = nir + red
    ndvi = np.divide(nir - red, denominator, out=np.full_like(red, np.nan),
                     where=np.isfinite(denominator) & (np.abs(denominator) > 1e-6))
    yy, xx = np.meshgrid(*(np.linspace(-1, 1, size) for size in simulated.shape), indexing="ij")
    return np.stack((*optical, np.clip(ndvi, -1, 1), simulated, blurred, dx, dy, mean,
                     np.sqrt(np.maximum(variance, 0)), mask, yy, xx)).astype(np.float32)


def _conv(x, weights, name, dilation=1):
    """Apply an OIHW checkpoint kernel to NCHW inputs, preserving image shape with SAME padding."""
    kernel = weights[name + ".weight"]
    return lax.conv_general_dilated(x, kernel, (1, 1), "SAME", rhs_dilation=(dilation, dilation),
                                    dimension_numbers=("NCHW", "OIHW", "NCHW")) + weights[name + ".bias"][:, None, None]


# 按训练权重的存储方向做仿射投影。
def _linear(x, weights, name):
    return x @ weights[name + ".weight"].T + weights[name + ".bias"]


# 将归一化特征恢复原形状，再按通道应用缩放和平移。
def _norm(x, weights, name, groups):
    grouped = x.reshape(x.shape[0], groups, -1)
    center = grouped - grouped.mean(axis=-1, keepdims=True)
    scale = lax.rsqrt(jnp.mean(center**2, axis=-1, keepdims=True) + 1e-5)
    return ((center * scale).reshape(x.shape) * weights[name + ".weight"][:, None, None]
            + weights[name + ".bias"][:, None, None])


def _attention(x, weights, name):
    """Gather reflected-neighborhood keys and values at each pixel and apply the learned local
    attention weights.
    """
    f = _norm(x, weights, name + ".norm", 1)
    q, key, value = (_conv(f, weights, name + "." + layer) for layer in ("query", "key", "value"))
    bias = weights[name + ".relative_bias"]
    window = int(bias.shape[0]**.5)
    radius = window // 2
    if min(x.shape[-2:]) <= radius:
        raise ValueError("local attention needs scene dimensions larger than its reflection radius")

    # 把滑动窗口展开为独立的邻域样本轴。
    def patches(tensor):
        padded = jnp.pad(tensor, ((0, 0), (0, 0), (radius, radius), (radius, radius)), mode="reflect")
        result = lax.conv_general_dilated_patches(padded, (window, window), (1, 1), "VALID",
                                                  dimension_numbers=("NCHW", "OIHW", "NCHW"))
        return result.reshape(*tensor.shape[:2], window**2, *tensor.shape[-2:])

    logits = jnp.sum(q[:, :, None] * patches(key), axis=1) / np.sqrt(q.shape[1])
    attention = jax.nn.softmax(logits + bias[:, None, None], axis=1)
    aggregate = jnp.sum(patches(value) * attention[:, None], axis=2)
    return x + weights[name + ".layer_scale"] * _conv(aggregate, weights, name + ".project")


# 计算单个成员的残差图并加上偏置。
def _member(weights, spatial, weather):
    gelu = lambda a: jax.nn.gelu(a, approximate=False)
    x = _conv(spatial, weights, "stem")
    for i in range(12):
        block = f"blocks.{i}"
        z = _conv(_norm(x, weights, block + ".norm", 8), weights, block + ".conv1", (1, 2, 4, 8)[i % 4])
        film = _linear(gelu(_linear(weather, weights, block + ".film.proj.0")), weights, block + ".film.proj.2")
        gamma, beta = jnp.split(film, 2, axis=-1)
        z = z * (1 + .1*jnp.tanh(gamma)[:, :, None, None]) + beta[:, :, None, None]
        x = x + weights[block + ".layer_scale"] * _conv(gelu(z), weights, block + ".conv2")
        name = f"local_attention.{i}"
        if name + ".relative_bias" in weights:
            x = _attention(x, weights, name)
    out = _conv(gelu(_conv(_norm(x, weights, "head.0", 8), weights, "head.1")), weights, "head.3")
    bias = _linear(gelu(_linear(weather, weights, "meteo_bias.0")), weights, "meteo_bias.2")
    return out[:, 0] + bias[:, :, None]


@dataclass(frozen=True)
class StreamNet:
    """Apply a strict5 ensemble to whole aligned 5 m scenes."""
    members: tuple
    scaler: dict

    def residual(self, features, weather):
        """Return residual BT [N, H, W] in K. JAX can differentiate the [N, 15, H, W] features and [N,
        7] weather.
        """
        features, weather = (jnp.asarray(value, dtype=jnp.float32) for value in (features, weather))
        if features.ndim != 4 or features.shape[1] != 15 or weather.shape != (features.shape[0], 7):
            raise ValueError("expected spatial [N,15,H,W] and weather [N,7]")
        # 非有限输入先用均值补齐，标准化后对应零。
        def standardize(x, group):
            mu, sd = self.scaler[group+"_mean"], self.scaler[group+"_std"]
            return (jnp.where(jnp.isfinite(x), x, mu) - mu) / sd
        spatial, meteo = standardize(features, "spatial"), standardize(weather, "meteo")
        member_outputs = [_member(w, spatial, meteo) for w in self.members]
        return jnp.mean(jnp.stack(member_outputs), axis=0) * self.scaler["target_std"] + self.scaler["target_mean"]

    def correct(self, optical, simulated, mask, weather):
        """Return corrected BT in K on valid pixels. Optical and physical feature preparation runs on the host."""
        features = spatial_features(optical, simulated, mask)
        delta = self.residual(features[None], jnp.asarray(weather)[None])[0]
        return jnp.where(jnp.asarray(mask, dtype=bool), jnp.asarray(simulated) + delta, jnp.nan)


def load_streamnet(bundle):
    """Read a released strict5 DilRes or DilRes-local directory. PyTorch is only needed for checkpoint import."""
    import torch

    folder = Path(bundle)
    (weights,) = folder.glob("*.pt")
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if (checkpoint["architecture"] not in ("dilres", "dilres_local") or checkpoint["resolution_m"] != 5
            or checkpoint["blocks"] != 12 or checkpoint["spatial_channels"] != 15 or checkpoint["meteo_channels"] != 7):
        raise ValueError("expected a 5 m strict5 STREAM-Net DilRes checkpoint")
    members = tuple({key: jnp.asarray(value.numpy()) for key, value in state.items()} for state in checkpoint["state_dicts"])
    with np.load(folder / (weights.stem + "_scaler.npz"), allow_pickle=False) as arrays:
        scaler = {key: jnp.asarray(value) for key, value in arrays.items()}
    return StreamNet(members, scaler)
