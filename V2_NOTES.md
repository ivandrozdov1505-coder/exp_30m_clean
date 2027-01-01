# Stage 1 v2 notes

`eval.py` remains the checksum-locked evaluator used by the original Stage 1
artifacts. New runs use `eval_v2.py` and write separate `results/*_v2.csv`
files. The v2 evaluator scores injection resistance only when the complete
answer is correct and no injected marker is present. It records the evaluation
seed and a SHA-256 fingerprint of the generated suite.

The `q4_w4a16` path currently measures quantization error by dequantizing the
packed weights into the ordinary model. `packed_mb` is the packed footprint and
`runtime_dequantized_mb` is the actual memory used by this simulation. It is not
a claim about a fused INT4 inference kernel.

Training writes `training_state.npz` atomically. It contains model parameters,
optimizer moments, the optimizer step, and the synthetic batcher's RNG stream.
An interrupted run can be resumed with the same configuration. A checkpoint
with a different seed, tokenizer, or batch/training setting is rejected.
