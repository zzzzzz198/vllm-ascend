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
There are no performance claims for 950PR.

## Origin and Differences

The [schedule](../mega_mhc/schedule.py) uses the local T after sequence sharding.
Rows 1 through 288 share split-K or row projections and an epilogue.
Larger qualified shapes use bounded mixed Cube/Vector programs with statically
scheduled waves or dynamic planes. Other sizes and capture-time cache misses
use the native Post, Pre and RMSNorm path. The mixed kernels stage results
in shared buffers or a projection workspace. One FP32 scratch allocation per
workspace lane is reused in stream order. Outputs have independent storage.

The BF16 projection rounds FP32 weights. Expect numerical differences.
Compare real model outputs independently from operator tolerances.
Warmup registers graph sizes and per-rank sizes. Explicit PrimFuncs compile
through TVM FFI outside capture and share the worker cache with inference.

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
