# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""GLM-5.3-Flash W8A8 MXFP8 Prefill on eight Ascend 950 NPUs.

Run with torchrun --standalone --nproc-per-node=8 test_glm53_flash_megamoe.py
--tokens 4096 --capacity 32768. Save p4 outputs with --save-dir DIR and use
--compare-dir DIR with the candidate wheel in a fresh process. Keep separate
JIT caches. The CANN accuracy gate is independent of the p4 comparison.
"""

import argparse
import inspect
import json
import os
import statistics
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu

from vllm_ascend.ops.fused_moe import deepgemm_mega_moe as dg
from vllm_ascend.ops.fused_moe.moe_utils import load_cann_mega_moe_ops

HIDDEN, INTERMEDIATE, EXPERTS, TOPK, EP = 4096, 2048, 288, 8, 8
LOCAL_EXPERTS = EXPERTS // EP
CLAMP = 10.0
CASES = ("random", "clamped", "hot", "masked", "empty_rank")


def routes(logits):
    # Correction bias affects selection only. Keep the original sigmoid scores.
    scores = logits.float().sigmoid()
    bias = torch.linspace(-0.05, 0.05, EXPERTS, device=logits.device)
    ids = (scores + bias).topk(TOPK, dim=-1).indices
    weights = scores.gather(-1, ids)
    return ids.int(), weights / weights.sum(-1, keepdim=True).clamp_min(1e-20) * 2.5


def make_weights(*shape):
    source = torch.randn(shape, dtype=torch.bfloat16, device="npu") * 0.02
    weights, scales = torch_npu.npu_dynamic_mx_quant(source, dst_type=torch.float8_e4m3fn, scale_alg=0)
    return weights, scales.contiguous().view(torch.uint8).reshape(*shape[:-1], shape[-1] // 32)


def make_experts(group, capacity, rank, mega):
    torch.npu.manual_seed(2917 + rank)
    w1, s1 = make_weights(LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN)
    w2, s2 = make_weights(LOCAL_EXPERTS, HIDDEN, INTERMEDIATE)
    torch.npu.manual_seed(2053)  # Replicate the shared expert across EP ranks.
    sw1, ss1 = make_weights(2 * INTERMEDIATE, HIDDEN)
    sw2, ss2 = make_weights(HIDDEN, INTERMEDIATE)

    def cann_scales(scales):
        return scales.unflatten(-1, (-1, 2)).view(torch.float8_e8m0fnu)

    # Preserve the original views before the production adapter installs NZ weights.
    reference: dict = dict(
        l1_weights_sf=list(cann_scales(s1).unbind()),
        l2_weights_sf=list(cann_scales(s2).unbind()),
        shared_l1_weights=[sw1.detach()],
        shared_l2_weights=[sw2.detach()],
        shared_l1_weights_sf=[cann_scales(ss1)],
        shared_l2_weights_sf=[cann_scales(ss2)],
        weight1_type=24,
        weight2_type=24,
        activation_clamp=CLAMP,
    )
    for name in ("shared_expert_quant_out_dtype", "shared_weight1_type", "shared_weight2_type"):
        if name in inspect.signature(mega).parameters:
            reference[name] = 24
    cann_weights = list(w1.unbind()), list(w2.unbind())

    shared = SimpleNamespace(
        layer=SimpleNamespace(
            gate_up_proj=SimpleNamespace(weight=sw1, weight_scale=ss1),
            down_proj=SimpleNamespace(weight=sw2, weight_scale=ss2),
        )
    )
    moe = SimpleNamespace(
        activation="silu",
        swiglu_limit=CLAMP,
        num_experts=EXPERTS,
        num_logical_experts=EXPERTS,
        num_local_experts=LOCAL_EXPERTS,
        experts_per_token=TOPK,
        deepgemm_packed_weights=dg.DeepGemmPackedWeights(num_shared_experts=1, mma_type="fp8xfp8"),
    )
    layer = SimpleNamespace(
        moe_config=moe,
        router=None,
        apply_router_weight_on_input=False,
        w13_weight=w1,
        w13_weight_scale=s1,
        w2_weight=w2,
        w2_weight_scale=s2,
        _deepgemm_mega_moe_shared_experts=lambda: shared,
    )
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=capacity),
        parallel_config=SimpleNamespace(use_ubatching=False),
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
        kv_transfer_config=None,
        lora_config=None,
    )
    with (
        patch.object(dg, "get_ep_group", return_value=group),
        patch.object(dg, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(dg, "get_current_vllm_config", return_value=config),
        patch.object(dg, "get_ascend_config", return_value=SimpleNamespace(rl_config=SimpleNamespace(enabled=False))),
    ):
        experts = dg.DeepGemmExperts(layer)
    return experts, layer, cann_weights, reference


def compare(actual, reference):
    assert actual.shape == reference.shape and actual.dtype == reference.dtype == torch.bfloat16
    a, b = actual.float(), reference.float()
    if not a.numel():
        return dict(finite=True, nrmse=0.0, max_abs=0.0)
    delta = a - b
    return dict(
        finite=bool(torch.isfinite(a).all() & torch.isfinite(b).all()),
        nrmse=(delta.square().mean() / b.square().mean().clamp_min(1e-30)).sqrt().item(),
        max_abs=delta.abs().max().item(),
    )


def latency_ms(fn, repeats, group):
    """Median of three warmed batches, taking the slowest EP rank in each."""
    for _ in range(5):
        fn()
    samples = []
    for _ in range(3):
        torch.npu.synchronize()
        dist.barrier(group=group.cpu_group)
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        end.synchronize()
        elapsed = torch.tensor([start.elapsed_time(end) / repeats], device="npu")
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=group.device_group)
        samples.append(elapsed.item())
    return statistics.median(samples)


def run(args, rank):
    group = SimpleNamespace(device_group=dist.new_group(backend="hccl"), cpu_group=dist.new_group(backend="gloo"))
    cann_group = dist.new_group(backend="hccl")
    cann_group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    allocate, mega = load_cann_mega_moe_ops()
    experts, layer, weights, kwargs = make_experts(group, args.capacity, rank, mega)
    buffer = allocate(
        cann_group,
        EXPERTS,
        max(16, args.tokens),
        TOPK,
        hidden=HIDDEN,
        intermediate_hidden=INTERMEDIATE,
        dispatch_quant_mode=4,
        dispatch_quant_out_dtype=24,
    )
    if rank == 0:
        print(json.dumps({"runtime": dg.load_deepgemm().__file__, "tokens": args.tokens, "capacity": args.capacity}))
    passed = True
    for seed, case in enumerate(CASES):
        torch.npu.manual_seed(3181 + rank + seed * 100)
        n = 0 if case == "empty_rank" and rank == 0 else args.tokens
        x = torch.randn((max(n, 1), HIDDEN), device="npu", dtype=torch.bfloat16)
        ids, probs = routes(torch.randn((max(n, 1), EXPERTS), device="npu"))
        if case == "clamped":
            x.mul_(4)
        if case == "hot":
            # One hot expert per rank keeps receive buffers bounded.
            hot = torch.arange(EP, dtype=torch.int32, device="npu") * LOCAL_EXPERTS
            ids = hot.expand(n, -1).contiguous()
        if not n:
            # CANN needs one local row. A zero dummy cannot affect other outputs.
            x.zero_()
            probs.zero_()
        routed = ids.clone()
        if case == "masked":
            # Exercise the partial-row fallback. CANN uses a valid ID with zero weight.
            routed[:, 3] = -1
            probs[:, 3] = 0
        actual = experts.apply(layer, x[:n], probs[:n], routed[:n]).routed_out
        ref, _ = mega(x, ids, probs, *weights, buffer, **kwargs)
        metrics = compare(actual, ref[:n])
        if case == "random" and args.repeats:
            metrics["deepgemm_ms"] = latency_ms(partial(experts.apply, layer, x, probs, routed), args.repeats, group)
            metrics["cann_ms"] = latency_ms(
                partial(mega, x, ids, probs, *weights, buffer, **kwargs), args.repeats, group
            )
        name = f"{case}-{args.tokens}-{args.capacity}-rank{rank}.pt"
        if args.save_dir:
            torch.save(actual.cpu(), args.save_dir / name)
        if args.compare_dir:
            baseline = torch.load(args.compare_dir / name, map_location="cpu", weights_only=True)
            metrics["p4_equal"] = torch.equal(actual.cpu().view(torch.uint8), baseline.view(torch.uint8))
        results: list[dict] = [{} for _ in range(EP)]
        dist.all_gather_object(results, metrics, group=group.cpu_group)
        if rank == 0:
            print(json.dumps({"case": case, "ranks": results}), flush=True)
        passed &= all(m["finite"] and m["nrmse"] < args.threshold and m.get("p4_equal", True) for m in results)
    dist.barrier(group=group.cpu_group)
    experts.buffer.destroy()
    assert passed, "Flash MegaMoE accuracy check failed. See per-rank results."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--capacity", type=int, default=32768)
    parser.add_argument("--repeats", type=int, default=0, help="Time the random case when positive")
    parser.add_argument("--threshold", type=float, default=0.01)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save-dir", type=Path)
    mode.add_argument("--compare-dir", type=Path)
    args = parser.parse_args()
    if int(os.environ["WORLD_SIZE"]) != EP or not 0 < args.tokens <= args.capacity:
        parser.error("Need EP8 and 0 < tokens <= capacity")
    if args.repeats < 0:
        parser.error("--repeats must be nonnegative")
    if args.compare_dir:
        for case in CASES:
            for rank in range(EP):
                path = args.compare_dir / f"{case}-{args.tokens}-{args.capacity}-rank{rank}.pt"
                if not path.is_file():
                    parser.error(f"Missing baseline {path}")
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        run(args, dist.get_rank())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
