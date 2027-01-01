"""True group-wise W4A16 quantization (group_size=32, FP32 norms/gates preserved).

Scheme (default: asymmetric UINT4 [0..15] with per-group FP16 scale & min/zero):
  - Weights are partitioned into contiguous groups of `group_size=32` along the input
    dimension (axis 0 for Flax nnx.Linear kernels `(in_features, out_features)`, and
    axis 1 for nnx.Embed `(vocab_size, d_model)` so each token vector is quantized
    independently along d_model).
  - Asymmetric mode (`symmetric=False`, default):
      q = round((w - w_min) / scale) clipped to [0, 15], where scale = (w_max - w_min) / 15.
      Both `scale` and `w_min` are stored in FP16 (10-bit mantissa -> high precision).
      Real footprint: 16 B nibbles + 4 B metadata = 20 B per 32 weights (5.00 bits/weight).
  - Symmetric mode (`symmetric=True`, optional):
      q = round(w / scale) clipped to [-8, 7], where scale = max(|w|) / 7.
      Stored as unsigned `(q + 8) in [0, 15]` with FP16 `scale`.
      Real footprint: 16 B nibbles + 2 B metadata = 18 B per 32 weights (4.50 bits/weight).
  - Two 4-bit nibbles are physically bit-packed into each `uint8` byte (`pack_int4` /
    `unpack_int4`) and round-trip unpacked for simulated W4A16 evaluation.
  - ALL RMSNorm weights (`norm`, `ln`), 1D scalars/vectors/gates (`alpha`, `delta`,
    `res_scale_lambda`, biases), and halting head vectors (`halt`) are kept strictly in FP32!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

_FP32_PRESERVED_TOKENS = ("norm", "ln", "bias", "halt")
# Use the smallest positive FP16 value. 1e-8 underflows to zero
# when converted to float16, which used to create NaNs on constant groups.
_FP16_SCALE_FLOOR = np.float32(np.finfo(np.float16).smallest_subnormal)


@dataclass
class PackedGroupW4:
    """Bit-packed 4-bit group-quantized tensor with real byte-size accounting."""

    packed_nibbles: np.ndarray  # uint8, 2 nibbles per byte
    scales: np.ndarray          # float16, shape (n_groups, other_dim)
    zeros: np.ndarray | None    # float16, shape (n_groups, other_dim) if asymmetric else None
    orig_shape: Tuple[int, int]
    axis: int
    group_size: int
    padded_axis_len: int
    symmetric: bool

    @property
    def nbytes(self) -> int:
        total = int(self.packed_nibbles.nbytes) + int(self.scales.nbytes)
        if self.zeros is not None:
            total += int(self.zeros.nbytes)
        return total


def pack_int4(nibbles: np.ndarray) -> np.ndarray:
    """Pack unsigned 4-bit integers in [0, 15] two-per-byte into uint8."""
    flat = np.asarray(nibbles, dtype=np.uint8).reshape(-1)
    if flat.size % 2 != 0:
        flat = np.concatenate([flat, np.zeros((1,), dtype=np.uint8)], axis=0)
    lo = flat[0::2] & np.uint8(0x0F)
    hi = (flat[1::2] & np.uint8(0x0F)) << np.uint8(4)
    return (lo | hi).astype(np.uint8)


def unpack_int4(packed: np.ndarray, num_elements: int) -> np.ndarray:
    """Unpack uint8 byte stream back into `num_elements` unsigned 4-bit integers in [0, 15]."""
    p = np.asarray(packed, dtype=np.uint8).reshape(-1)
    lo = p & np.uint8(0x0F)
    hi = (p >> np.uint8(4)) & np.uint8(0x0F)
    out = np.empty((p.size * 2,), dtype=np.uint8)
    out[0::2] = lo
    out[1::2] = hi
    return out[:num_elements]


def quantize_tensor_w4a16(
    weight: np.ndarray,
    group_size: int = 32,
    axis: int = 0,
    symmetric: bool = False,
) -> Tuple[PackedGroupW4, np.ndarray]:
    """Quantize a 2D weight tensor along `axis` in groups of `group_size`, bit-pack, and dequantize.

    Returns:
        (packed_obj, dequantized_fp32_array)
    """
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {w.shape}")
    if axis not in (0, 1):
        raise ValueError(f"axis must be 0 or 1, got {axis}")
    if not isinstance(group_size, (int, np.integer)) or group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")

    if not w.size or not np.isfinite(w).all() or np.max(np.abs(w)) > np.finfo(np.float16).max:
        raise ValueError("W4A16 needs nonempty finite weights representable in FP16")
    orig_shape = (int(w.shape[0]), int(w.shape[1]))
    # Move grouped axis to axis 0 -> shape (K, N)
    w_kn = w if axis == 0 else w.T
    k, n = w_kn.shape

    pad_k = (group_size - (k % group_size)) % group_size
    if pad_k > 0:
        w_kn = np.pad(w_kn, ((0, pad_k), (0, 0)), mode="constant", constant_values=0.0)
    k_pad = w_kn.shape[0]
    n_groups = k_pad // group_size

    # Reshape to (n_groups, group_size, N)
    w_g = w_kn.reshape(n_groups, group_size, n)

    valid_rows = np.arange(k_pad, dtype=np.int32).reshape(n_groups, group_size, 1) < k

    if symmetric:
        # Ignore synthetic padding when computing the range.  Including zero
        # padding widens the last group's range for one-sided weights.
        max_abs = np.max(np.where(valid_rows, np.abs(w_g), 0.0), axis=1)  # (G, N)
        scales_f16 = np.maximum(max_abs / 7.0, _FP16_SCALE_FLOOR).astype(np.float16)
        scales_f32 = scales_f16.astype(np.float32)[:, None, :]
        w_for_quant = np.where(valid_rows, w_g, 0.0)
        q_signed = np.clip(np.round(w_for_quant / scales_f32), -8, 7).astype(np.int8)
        nibbles = (q_signed + 8).astype(np.uint8)
        zeros_f16 = None
    else:
        w_min = np.min(np.where(valid_rows, w_g, np.inf), axis=1)  # (G, N)
        w_max = np.max(np.where(valid_rows, w_g, -np.inf), axis=1)  # (G, N)
        zeros_f16 = w_min.astype(np.float16)
        zeros_f32 = zeros_f16.astype(np.float32)
        span = np.maximum(w_max - zeros_f32, 0.0)
        scales_f16 = np.maximum(span / 15.0, _FP16_SCALE_FLOOR).astype(np.float16)
        scales_f32 = scales_f16.astype(np.float32)[:, None, :]
        # Map synthetic rows to the group's minimum. They are trimmed after
        # dequantization and therefore cannot affect the reconstructed tensor.
        w_for_quant = np.where(valid_rows, w_g, zeros_f32[:, None, :])
        nibbles = np.clip(
            np.round((w_for_quant - zeros_f32[:, None, :]) / scales_f32), 0, 15
        ).astype(np.uint8)

    packed_bytes = pack_int4(nibbles)
    packed_obj = PackedGroupW4(
        packed_nibbles=packed_bytes,
        scales=scales_f16,
        zeros=zeros_f16,
        orig_shape=orig_shape,
        axis=axis,
        group_size=group_size,
        padded_axis_len=k_pad,
        symmetric=symmetric,
    )

    deq = dequantize_tensor_w4a16(packed_obj)
    return packed_obj, deq


def dequantize_tensor_w4a16(packed: PackedGroupW4) -> np.ndarray:
    """Unpack 4-bit nibbles and reconstruct FP32 weight tensor matching W4A16 dequantization."""
    k_pad = packed.padded_axis_len
    n_groups = k_pad // packed.group_size
    other_dim = packed.orig_shape[1] if packed.axis == 0 else packed.orig_shape[0]
    num_elems = k_pad * other_dim

    nibbles = unpack_int4(packed.packed_nibbles, num_elems).reshape(n_groups, packed.group_size, other_dim)
    scales_f32 = packed.scales.astype(np.float32)[:, None, :]

    if packed.symmetric:
        q_signed = nibbles.astype(np.float32) - 8.0
        w_kn = (q_signed * scales_f32).reshape(k_pad, other_dim)
    else:
        assert packed.zeros is not None
        zeros_f32 = packed.zeros.astype(np.float32)[:, None, :]
        w_kn = (zeros_f32 + nibbles.astype(np.float32) * scales_f32).reshape(k_pad, other_dim)

    orig_k = packed.orig_shape[0] if packed.axis == 0 else packed.orig_shape[1]
    w_kn = w_kn[:orig_k, :]
    return w_kn if packed.axis == 0 else w_kn.T


def _path_str(path: Tuple[Any, ...]) -> str:
    parts = []
    for k in path:
        if hasattr(k, "key"):
            parts.append(str(k.key))
        elif hasattr(k, "name"):
            parts.append(str(k.name))
        elif hasattr(k, "idx"):
            parts.append(str(k.idx))
        else:
            parts.append(str(k))
    return ".".join(parts)


def _should_quantize_param(
    path_name: str,
    shape: Tuple[int, ...],
    quantize_embeddings: bool,
) -> Tuple[bool, int]:
    """Decide whether a parameter is quantized to W4A16 and along which axis.

    Returns:
        (should_quantize, quant_axis)
    """
    low = path_name.lower()
    # Strictly preserve ALL RMSNorms, 1D scalars/vectors/gates, biases, and halting head in FP32
    if len(shape) < 2 or min(shape) <= 1:
        return False, 0
    if any(tok in low for tok in _FP32_PRESERVED_TOKENS):
        return False, 0

    if "embed" in low:
        # Embed shape is (vocab_size, d_model): group along d_model (axis=1)
        return bool(quantize_embeddings), 1

    # Flax nnx.Linear kernel shape is (in_features, out_features): group along input dim (axis=0)
    return True, 0


def quantize_model_w4a16(
    model: nnx.Module,
    group_size: int = 32,
    symmetric: bool = False,
    quantize_embeddings: bool = True,
) -> Tuple[nnx.Module, Dict[str, Any]]:
    """Create a W4A16-quantized copy of `model` (original is NOT mutated) + real memory stats.

    All RMSNorm weights, 1D gates/scalars, biases, and halting vectors remain strictly FP32.
    Eligible 2D weight matrices are genuinely quantized, bit-packed to uint8 (2x INT4/byte),
    unpacked, and dequantized into the copied model for exact W4A16 evaluation.
    """
    graphdef, state = nnx.split(model)

    total_params = 0
    packed_bytes = 0
    fp32_bytes = 0
    bf16_bytes = 0
    rel_errors: List[float] = []
    n_quantized = 0
    n_fp32_preserved = 0
    fp32_preserved_names: List[str] = []

    def _transform_leaf(path: Tuple[Any, ...], leaf: Any) -> Any:
        nonlocal total_params, packed_bytes, fp32_bytes, bf16_bytes
        nonlocal n_quantized, n_fp32_preserved

        is_var_state = not isinstance(leaf, (jax.Array, np.ndarray)) and hasattr(leaf, "value")
        arr = leaf.value if is_var_state else leaf
        if not isinstance(arr, (jax.Array, np.ndarray)):
            return leaf

        arr_np = np.asarray(arr, dtype=np.float32)
        shape = tuple(int(d) for d in arr_np.shape)
        n_elem = int(arr_np.size)
        name = _path_str(path)

        total_params += n_elem
        fp32_bytes += n_elem * 4

        do_quant, axis = _should_quantize_param(name, shape, quantize_embeddings=quantize_embeddings)
        if do_quant:
            packed_obj, deq_np = quantize_tensor_w4a16(
                arr_np, group_size=group_size, axis=axis, symmetric=symmetric
            )
            packed_bytes += packed_obj.nbytes
            bf16_bytes += n_elem * 2

            denom = float(np.linalg.norm(arr_np)) + 1e-12
            rel_err = float(np.linalg.norm(arr_np - deq_np) / denom)
            rel_errors.append(rel_err)
            n_quantized += 1

            new_arr = jnp.asarray(deq_np, dtype=jnp.float32)
        else:
            # Strictly preserved in FP32
            packed_bytes += n_elem * 4
            bf16_bytes += n_elem * 4
            n_fp32_preserved += 1
            fp32_preserved_names.append(name)
            new_arr = jnp.asarray(arr_np, dtype=jnp.float32)

        if is_var_state:
            return leaf.replace(value=new_arr)
        return new_arr

    new_state = jax.tree_util.tree_map_with_path(_transform_leaf, state)
    quantized_model = nnx.merge(graphdef, new_state)

    mb = 1024.0 * 1024.0
    stats: Dict[str, Any] = {
        "group_size": int(group_size),
        "scheme": "symmetric_int4_fp16scale" if symmetric else "asymmetric_uint4_fp16scale_min",
        "quantize_embeddings": bool(quantize_embeddings),
        "total_params": total_params,
        "packed_bytes": packed_bytes,
        "packed_mb": packed_bytes / mb,
        "fp32_bytes": fp32_bytes,
        "fp32_mb": fp32_bytes / mb,
        "bf16_bytes": bf16_bytes,
        "bf16_mb": bf16_bytes / mb,
        # The evaluator currently unpacks/dequantizes into ordinary FP32 model
        # arrays. This is a faithful weight-rounding simulation, not a packed
        # INT4 runtime kernel, so report the actual in-memory representation too.
        "runtime": "dequantized_fp32_simulation",
        "runtime_dequantized_bytes": total_params * 4,
        "runtime_dequantized_mb": (total_params * 4) / mb,
        "compression_ratio_vs_fp32": fp32_bytes / max(packed_bytes, 1),
        "compression_ratio_vs_bf16": bf16_bytes / max(packed_bytes, 1),
        "effective_bits_per_param": 8.0 * packed_bytes / max(total_params, 1),
        "mean_rel_error": float(np.mean(rel_errors)) if rel_errors else 0.0,
        "max_rel_error": float(np.max(rel_errors)) if rel_errors else 0.0,
        "n_quantized_tensors": n_quantized,
        "n_fp32_preserved_tensors": n_fp32_preserved,
        "fp32_preserved_names": fp32_preserved_names,
    }
    return quantized_model, stats
