"""Portable p_N weights and atomic restart snapshots for Flax NNX."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx


def _json_default(value):
    """Convert RNG and NumPy scalar values carried by the batcher state."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _arrays(module, prefix):
    return {f"{prefix}_{i}": np.asarray(x)
            for i, x in enumerate(jax.tree.leaves(nnx.state(module)))}


def _restore(module, data, prefix):
    leaves, structure = jax.tree.flatten(nnx.state(module))
    keys = [f"{prefix}_{i}" for i in range(len(leaves))]
    if {key for key in data.files if key.startswith(prefix + "_")} != set(keys):
        raise ValueError(f"Checkpoint array names do not match {prefix} state")
    values = []
    for key, leaf in zip(keys, leaves):
        value = data[key]
        if value.shape != leaf.shape or value.dtype != leaf.dtype:
            raise ValueError(f"Incompatible {key}: {value.shape}/{value.dtype}, "
                             f"expected {leaf.shape}/{leaf.dtype}")
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite checkpoint array {key}")
        values.append(jnp.asarray(value))
    nnx.update(module, jax.tree.unflatten(structure, values))


def _save(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def save_weights_npz(model, path: Path):
    _save(path, _arrays(model, "p"))


def load_weights_npz(model, path: Path):
    with np.load(path, allow_pickle=False) as data:
        _restore(model, data, "p")


def save_snapshot(path, model, optimizer, batcher, meta):
    # A single rename commits weights, moments, counters and RNG together.
    payload = {"meta": meta, "stream": batcher.state_dict()}
    _save(path, {**_arrays(model, "p"), **_arrays(optimizer, "opt"),
                 "metadata": json.dumps(payload, allow_nan=False, default=_json_default)})


def read_snapshot(path):
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["metadata"]))["meta"]


def load_snapshot(path, model, optimizer, batcher):
    with np.load(path, allow_pickle=False) as data:
        _restore(model, data, "p")
        _restore(optimizer, data, "opt")
        payload = json.loads(str(data["metadata"]))
    (version, state, gaussian), counter = payload["stream"]
    batcher.load_state_dict(((version, tuple(state), gaussian), counter))
    if int(optimizer.step[...]) != payload["meta"]["step"]:
        raise ValueError("Checkpoint optimizer step mismatch")
