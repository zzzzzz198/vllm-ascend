# TileLang megaMHC

## Description

GLM-5.3-Flash defers one layer's residual update until the next mHC block.
This operator combines that update, mixing projection, Sinkhorn iterations,
input contraction and RMSNorm. It returns new residual, post, combination
and normalized activation tensors in that order. Inputs remain unchanged.

## Parameters

| Argument | Shape and dtype | Meaning |
| --- | --- | --- |
| `x`, `residual` | BF16 [T, 4096], [T, 4, 4096] | Branch result and residual streams |
| `post`, `comb` | FP32 [T, 4, 1], [T, 4, 4] | Deferred mixing coefficients |
| `fn`, `scale`, `base` | FP32 [24, 16384], [3], [24] | Projection and affine weights |
| `norm` | [4096] | Layer RMSNorm weights |
| `weight`, `packed`, `gamma` | BF16 [32, 16384], BF16 [16, 32, 1024], FP32 [4096] | Derived weights refreshed after loading |
| `norm_eps`, `rms_eps`, `hc_eps` | floats | Layer RMSNorm, mixing RMSNorm and mHC stabilization |

The four outputs match the shapes and dtypes of `residual`, `post`, `comb` and `x`.
The custom op registers a FakeTensor implementation for graph compilation.

## Constraints

Enable explicitly with `ascend_fusion_config.enable_tilelang_mega_mhc`.
Requires the A5 TileLang image, 32 Cube cores, contiguous local NPU inputs,
four streams, post multiplier 2 and 20 Sinkhorn iterations. The decoder
preserves the native dense norm-quant path, initial Pre and final Post.
LoRA and unsupported model layouts retain the original implementation.
Performance depends on the local token count and graph capture sizes.

## Origin and Differences

The [schedule](../mega_mhc/schedule.py) uses the local T after sequence sharding.
Rows 1 through 288 use a projection kernel and an epilogue.
On 32-Cube Ascend 950PR devices, the projection for up to 60 rows
reads the existing packed BF16 weights
and splits the hidden dimension across four Cube blocks per row tile.
Each block uses two vector producers and FP32 partial sums. Row tiles
have height four up to 24 tokens and eight through 60 tokens.
The epilogue assigns one vector block per activation and one additional
block per group of 16 Sinkhorn matrices. The two groups independently
read the FP32 projection and RMS partials. At 60 rows all 64 vector cores
have work. Only valid output rows are stored. Each group of four SIMD
lanes represents one matrix. Four diagonal registers share an FP32
reciprocal per lane after the initial softmax. This can change FP32 rounding
compared with four divisions. All 20 iterations run.
The intermediate buffers fit the existing persistent workspace.
Rows 61 through 288 retain the original per-block epilogue.
On 950PR, the packed projection for 177 through 192 rows uses 12-row tiles and
two K partitions, keeping the entire grid within 32 Cube blocks.
Other devices retain the original schedule, including 16 K partitions for
1 through 24 rows. The same device selection applies during warmup and replay.
Larger qualified shapes use bounded mixed Cube/Vector programs with statically
scheduled waves or dynamic planes. Cache misses use fused CANN MegaMhc
when the plugin exposes the binding and confirms availability for eligible
inputs. Otherwise they use native Post, Pre and RMSNorm. The mixed kernels stage results
in shared buffers or a projection workspace. One FP32 scratch allocation per
workspace lane is reused in stream order. Outputs have independent storage.

The BF16 projection rounds FP32 weights. Expect numerical differences.
Compare real model outputs independently from operator tolerances.
Startup registers graph capture sizes, integer `compile_sizes` and their
per-rank sizes. Without fused CANN, the scheduler's `max_num_batched_tokens`
and its per-rank size are included too. The worker deduplicates
specializations and compiles them through TVM FFI before graph capture.
For example, explicitly compiling 1024 on TP8 registers 1024 and 128. Include
other frequent prefill sizes in `compile_sizes` if the extra startup cost
is acceptable. Eager and captured requests only read the worker cache.
With JIT warmup disabled, cold keys stay on the native path.

## Test Cases

Run the CPU dispatch tests and the A5 device suite from the repository root.

```bash
pytest -q tests/ut/ops/tilelang/test_mega_mhc.py
pytest -q tests/e2e/nightly/single_node/ops/tilelang/test_mega_mhc.py
```

The device suite checks all four outputs against a PyTorch reference on a
non-default stream, then replays a graph with changed activations. Each
tensor requires 99.9% of elements within the absolute or relative threshold
of 0.004 for BF16 and 0.0001 for FP32.

## Example

Add the following option to a GLM-5.3-Flash launch and keep the checkpoint,
parallelism, capture sizes and request set fixed for the baseline run.

```bash
--additional-config '{"ascend_fusion_config":{"enable_tilelang_mega_mhc":true}}'
```

Confirm the worker logs contain `Running TileLang megaMHC` before attributing
any change to this operator. Omit the flag to restore the original behavior.
