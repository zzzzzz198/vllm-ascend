# GLM-5.3-Flash W8A8 MXFP8 在 A5 上的验证

本分支基于 [#24450](https://github.com/vllm-project/vllm-ascend/pull/24450) 的
DeepGEMM-Ascend 补丁。原版 0.1.6 的 MegaMoE 只接受 FP4 路由专家。
分支单独构建 FP8 扩展，在第二次 GEMM 后按路由权重合并，保留原有 GLM Router。
模型的 KDA、稀疏注意力和 mHC 沿用原实现。

| 项目 | 预期值或验证范围 |
| --- | --- |
| 目标硬件 | 8 张 32 Cube Ascend 950，EP 组内需支持 UBMEM |
| 模型 | Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8，BF16 隐藏状态，E4M3 权重，组大小 32，MAX_EXPONENT |
| MoE | H=4096，I=2048，288 个路由专家，EP8 每卡 36 个，1 个共享专家 |
| 路由 | Sigmoid 加校正偏置选 Top8，用原分数归一化，乘 2.5，SwiGLU 截断值 10 |
| 运行范围 | TP1、线性专家布局、Prefill 或单机混部。独立 Decode 沿用原配置 |
| 限制 | 不支持 EPLB、MoE LoRA、睡眠与 RL 重载、36 Cube 或 POD 后端 |
| 验证进度 | CPU 检查覆盖分支选择、权重形状和缩放。A5 编译、算子对比、真实权重、MTP5、图模式和多模态均待验证 |

## 1. 构建与检查

在匹配本分支的 A5 开发容器中加载 CANN 9.3、ATB 环境，准备匹配的
vLLM、torch、torch_npu、cann_ops_transformer、C++20 工具链与 libdw-dev。
框架复用了 CANN MegaMoE 通信入口。第一次使用新形状会触发 JIT，需要可写缓存。
以下命令从本仓库根目录执行。SOC_VERSION 以机器实际型号为准。

```bash
export SOC_VERSION=ascend950dt_9582
export DG_JIT_CACHE_DIR="$HOME/.cache/glm53-flash/deep_gemm"
mkdir -p "$DG_JIT_CACHE_DIR"
COMPILE_CUSTOM_KERNELS=1 python3 -m pip install -e . --no-build-isolation --no-deps
python3 -I -S cmake/deepgemm/verify_install.py
python3 - <<'PY'
import torch, torch_npu
from vllm_ascend.third_party.deepgemm import load_deepgemm_for_megamoe
print(load_deepgemm_for_megamoe().__file__)
print([torch.npu.get_device_properties(i).cube_core_num for i in range(torch.npu.device_count())])
PY
```

构建会按 [build.cmake](build.cmake) 固定的提交下载源码和子模块。
只复制 Python 文件无法加载原生扩展。外部 deep_gemm 仍用于 W4A8 等路径。

## 2. 先做 EP8 算子对比

以下测试使用合成权重，在相同输入、路由与截断参数下与 CANN 比较。
每个进程的 tokens 表示该 rank 的本地输入量。

```bash
set -e
for args in '--tokens 16' '--tokens 256 --pattern hot' '--tokens 256 --empty-rank 0' '--tokens 4096'; do
  python3 -m torch.distributed.run --standalone --nproc-per-node=8 --module \
    tests.e2e.nightly.single_node.ops.test_deepinfer_megamoe --glm53-flash $args
done
```

检查每个 rank 的 `FUSED_ACCURACY`。要求输出有限、专家计数一致、NRMSE 小于 0.01。
`FUSED_RESULT` 报告配对延迟。空 rank 的 CANN 参考实现有补位，耗时仅供排错。

## 3. 真实权重单机验证

按实际挂载路径设置 MODEL。以下基于仓库 PCP8 eager 用例，先验证 128K、16 并发配置。
模型声明的 1M 上下文上限需要另行验证。

```bash
cd /workspace
export MODEL=/home/models/GLM-5.3-Flash-w8a8-mxfp8
export VLLM_USE_V2_MODEL_RUNNER=1 HCCL_BUFFSIZE=1024
vllm serve "$MODEL" --served-model-name glm --host 127.0.0.1 --port 8000 \
  --distributed-executor-backend mp --tensor-parallel-size 1 --data-parallel-size 1 \
  --prefill-context-parallel-size 8 --enable-expert-parallel --enforce-eager \
  --quantization ascend --dtype bfloat16 --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --max-model-len 131072 --max-num-seqs 16 --max-num-batched-tokens 8192 \
  --trust-remote-code --no-use-replayssm --limit-mm-per-prompt '{"image":1,"video":0}' \
  --kernel-config '{"moe_backend":"deep_gemm_mega_moe"}' \
  --additional-config '{"enable_fused_mc2":3,"enable_shared_expert_dp":true,"enable_flashcomm1":true}'
```

另开终端检查真实回复，确认启动日志出现
`DeepGEMM W8A8 MegaMoE fp8xfp8: EP=8 local=36 H=4096 I=2048 topk=8 shared=1`。
通过 profiler 的 `deep_gemm::mega_moe::mega_moe_impl` 确认实际执行。

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"glm","prompt":"1+1=","max_tokens":32,"temperature":0}'
```

确认输出非空后，加入 `--speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":true}'`
复测并补充图文请求。合成算子测试和启动成功都无法代替真实权重精度评估。

## 4. P/D 对照和回退

沿用 [GLM-5.3-Flash 部署教程](../../docs/source/tutorials/models/GLM5.3-Flash.md) 的 950DT 方案。
仅在 P 端追加上面的 kernel-config，保留原 PCP8、MTP5、ReplaySSM 等参数。
指定 DeepGEMM 后框架会选择模式 3。D 端不要配置这个后端。
切换方案时重启服务，按同样的请求、并发与缓存状态比较精度、TTFT、输入吞吐和 MoE 耗时。

| 方案 | P 端 moe_backend | enable_fused_mc2 |
| --- | --- | --- |
| 原始基线 | auto | 2 |
| 共享专家融合基线 | auto | 3 |
| 本分支 | deep_gemm_mega_moe | 3 |

回退时删除 P 端 kernel-config，恢复原来的模式 2 后重启。权重经过专用重排，运行中不能切换。
