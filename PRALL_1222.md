# prall_1222 算子集成与回退记录

目标为 [zzzzzz198/vllm-ascend 的 prall_1222 分支](https://github.com/zzzzzz198/vllm-ascend/tree/prall_1222)，起点为 `041844ba98b2ed4eeef45d9bc764d462bc503432`。每个算子按共同祖先做三方合并，再把净改动压成一个提交，保留目标分支后续已合入的变更。原始 22 个提交按来源列在文末。QSFA 取自 Li Jiahang 的草稿 PR，保留其作者信息，后续 PR 变更不会自动同步。

## 单算子回退

在干净且已同步的 `prall_1222` 上只执行所需行的命令。回退请使用**集成提交**，原始 SHA 供审查和定位使用。

| 算子 | 来源及快照 | 集成提交 | 单独撤销 |
| --- | --- | --- | --- |
| ChunkKDA32 · prefill | [chunkkda32](https://github.com/zzzzzz198/vllm-ascend/tree/chunkkda32) · `a09f6003de` | [`7b9ff5e94d23`](https://github.com/zzzzzz198/vllm-ascend/commit/7b9ff5e94d236388b06e136b66995cc0cdcf2fdb) | `git revert -s 7b9ff5e94d23` |
| Fused KDA · decode | [fused_kda_1208](https://github.com/zzzzzz198/vllm-ascend/tree/fused_kda_1208) · `0a9f805076` | [`465c9db882a2`](https://github.com/zzzzzz198/vllm-ascend/commit/465c9db882a2c9e947a191d1a672d3daef319c05) | `git revert -s 465c9db882a2` |
| MegaMhc · mHC Post/Pre | [megamhc](https://github.com/zzzzzz198/vllm-ascend/tree/megamhc) · `1d7dc96ba9` | [`8cdba266f076`](https://github.com/zzzzzz198/vllm-ascend/commit/8cdba266f076b18159f74febd4d99cab6e57d227) | `git revert -s 8cdba266f076` |
| QSFA · packed FP8 C8 | [PR #25580](https://github.com/vllm-project/vllm-ascend/pull/25580) · `7bd6264b4f` | [`d7fdb47dce25`](https://github.com/zzzzzz198/vllm-ascend/commit/d7fdb47dce25f44494bcdca769e13fd13f7e3385) | `git revert -s d7fdb47dce25` |

回退前可用 `git show --stat <集成提交>` 检查范围。如果后续代码引起冲突，先用 `git status` 查看，解决并暂存相关文件后执行 `git revert --continue`。要取消本次操作用 `git revert --abort`。需要恢复算子时，对新生成的回退提交再次执行 `git revert -s`。涉及 MegaMhc 时重新构建 C++ 扩展，重启 worker 后再验证。

如需一次撤销四项并保留本文，按以下顺序操作。只在四项都仍然生效时执行。

```bash
git revert --no-commit d7fdb47dce25 8cdba266f076 465c9db882a2 7b9ff5e94d23
git diff --cached --stat
git commit -s -m "chore: revert the four prall_1222 operator integrations"
```

在没有其他后续改动的情况下，下列对比应为空。完成验证后用普通推送同步分支。

```bash
git diff --exit-code 041844ba98b2ed4eeef45d9bc764d462bc503432 HEAD -- . ':(exclude)PRALL_1222.md'
```

## 冲突处理

在 `7b9ff5e9` 上合入 `origin/fused_kda_1208` 时，Git 报告两处内容冲突。两边都在 A5 的 `FLA_GDN_PREFILL_CHUNK32` 与 `FP8_ATTENTION` 之间插入了一项。任取一边都会让另一条调用路径在 A5 上失去硬件资格。

| 文件 | 处理及依据 |
| --- | --- |
| `vllm_ascend/device/hardware_profile.py` | 保留两个独立枚举。将 `FLA_KDA_PREFILL_CHUNK32` 留在 FLA 组，将 `TILELANG_KDA_VERIFY` 放在 A5 的 `SUPPORT_TILELANG` 后。两项属于同一个能力集合，位置不改变判定，分开插入可避免回退时互相干扰。其他设备的能力集合不变。 |
| `tests/ut/device/test_hardware_profile.py` | 在 A5 的预期集合中按生产代码的两个位置同时保留新项。继续逐设备比较完整集合，防止缺项或误开。MegaMhc 在 `CANN_MEGAMOE` 前独立登记，未触及以上插入点。 |

另外复查了自动合并涉及的调用路径。

- **KDA 预填充与解码**。`models/glm5next/kda.py` 中投影保留原始 beta。含 prefill 的批次由 `try_fused_kda` 在写入前拒绝，进入已有核心路径。A5 的 chunk 分支复用 `gdn_attn_builder.py` 已构造的 32-token 描述符，在核内执行 sigmoid。其余设备沿用 64-token 描述符和预处理 beta。纯解码满足 ReplaySSM、模型形状、TileLang、缓存等条件时才能融合，成功后跳过重复的门控 RMSNorm。拒绝时原始路径仍执行归一化。保留 QKV IProj TP 处理和 FP32 提交缓存。补充了 TileLang 算子目录中的 Fused KDA 链接。
- **MegaMhc**。沿用指定 `megamhc` 分支的 CANN 实现。核对 NPU 和 Meta 注册、返回顺序与 GLM 调用一致。启用需要重新构建扩展并提供支持融合 Sinkhorn 的 ops-transformer PR16270+。缺少绑定、符号或 FP32 归一化权重缓存时保留旧路径。加载或重载权重时原位刷新缓存。
- **QSFA**。`attention/sfa_v1.py` 保留目标分支的 TurboQuant 空行和图填充遮罩。仅在 packed FP8 NoPE C8 路径尝试 TileLang。专用 PCP 预填充和无 PCP 纯解码各自检查批次与布局，未预热时回到原生 C8。保留显式传入的 block table。保留目标分支其他 CI 配置，新增单卡测试的耗时和 A5 路由，并补充路由说明及 25580 发布记录。

## 验证范围

代码快照为 `d7fdb47dce25f44494bcdca769e13fd13f7e3385`。四个算子合计修改 37 个文本文件，不含图片。本文单独提交。

- 在独立索引和临时工作区分别执行四次单项 `git revert -n`，每次生成的树都与仅合入其他三项的树一致。全量逆序撤销后树为 `f95f4f3e9588d90eda7d0418a4eb0c162841580a`，与起点一致。另用 `git merge-tree` 核对 16 种组合之间的 32 次单步撤销，均匹配。
- Windows CPU 下运行 `python -m pytest --noconftest -q tests/ut/ops/test_tilelang_kda.py`，252 项通过。该测试文件自行模拟加速器依赖。
- 另有 126 项隔离 CPU 测试通过。使用仓库锁定的 vLLM `1d22502093e57b0b8edbe2a4ee9d5c5ad42c80c2` 的 JIT 注册、权重加载和 mHC 参考实现，按需提取模型方法并模拟缺失依赖。覆盖硬件能力、chunk32/64 描述符与状态写回、混合批次拒绝融合、解码分派与图描述符、MegaMhc 调用与回退、缓存原位刷新、QSFA 冷热缓存和动态形状。常规 pytest 在共享 conftest 导入 vLLM 时中止，隔离检查无法覆盖完整模型导入和运行。
- 26 个 Python 文件通过 Ruff 检查、格式检查与 `py_compile`，`git diff --check` 通过。`bash format.sh ci` 未全绿。Windows 钩子找不到 `/bin/bash`、ShellCheck 或可用的 `python3` 命令。使用本机 Python 另行运行长函数、Meta 符号形状和 runner 标签检查，用 Git 搜索复核日志规则。未完成 Gitleaks 和 ShellCheck。
- 本机无昇腾 NPU、CANN、torch-npu 和 TileLang，未编译扩展或实测设备精度、图回放及整模性能。不能从 CPU 结果推断性能提升。

在具备依赖的 A5 环境优先验证以下用例，并以原分支对照 GLM-5.3-Flash 的 prefill、普通及 MTP decode、混合批次与图回放。检查实际命中路径以及下一步的缓存状态。

```bash
python -m pytest -q tests/ut/device/test_hardware_profile.py \
  tests/ut/models/test_glm5next_{kda_contracts,kda_dispatch,pcp_metadata,mhc}.py \
  tests/ut/ops/test_tilelang_kda.py tests/ut/ops/tilelang/test_qsfa_dispatch.py \
  tests/ut/model_executor/warmup/test_{ascend_tilelang_jit_warmup,qsfa_nope}.py \
  tests/ut/attention/test_sfa_v1.py
python -m pytest -q tests/e2e/pull_request/one_card/test_tilelang_{integration,qsfa}.py \
  tests/e2e/nightly/single_node/ops/singlecard_ops/test_mega_mhc.py
```

## 来源提交明细

各组按提交先后排列。集成提交的正文也记录了共同祖先和全部原始 SHA。

### ChunkKDA32 · prefill

集成提交 `7b9ff5e94d236388b06e136b66995cc0cdcf2fdb`

共同祖先 `70f7d1bd54a0f695b97041cbf5e23d8d8602b83c`

- [`795a4e01bb0a5a80a080e341755fa71ed4645f84`](https://github.com/zzzzzz198/vllm-ascend/commit/795a4e01bb0a5a80a080e341755fa71ed4645f84) perf: enable A5 chunk32 for GLM KDA prefill
- [`f7220206a5da580560f5e739638d07aee4a29c45`](https://github.com/zzzzzz198/vllm-ascend/commit/f7220206a5da580560f5e739638d07aee4a29c45) perf: reuse chunk32 metadata for GLM KDA
- [`a09f6003decff2278b1565d587f900542685c9b1`](https://github.com/zzzzzz198/vllm-ascend/commit/a09f6003decff2278b1565d587f900542685c9b1) test: make the KDA chunk descriptor selection observable

### Fused KDA · decode

集成提交 `465c9db882a2c9e947a191d1a672d3daef319c05`

共同祖先 `b2a5e624f3070581fc090a298b39c17ec0688d39`

- [`7d23a9737f04f51405170d33aaa5ad081f36c86f`](https://github.com/zzzzzz198/vllm-ascend/commit/7d23a9737f04f51405170d33aaa5ad081f36c86f) perf: integrate Fused KDA for GLM-5.3-Flash A5 decode
- [`b4d9a53070aad4ab76afccb51a59f98836280649`](https://github.com/zzzzzz198/vllm-ascend/commit/b4d9a53070aad4ab76afccb51a59f98836280649) fix: evaluate fused KDA TileLang tensor annotations eagerly
- [`611d322f5a70b51648e0c7def71cba61e3d78c12`](https://github.com/zzzzzz198/vllm-ascend/commit/611d322f5a70b51648e0c7def71cba61e3d78c12) test: cover Fused KDA through the GLM forward entry point
- [`fbd0d408eb98391f32d52965db4de8ae1f22c890`](https://github.com/zzzzzz198/vllm-ascend/commit/fbd0d408eb98391f32d52965db4de8ae1f22c890) perf: support QKV IProj TP in GLM Fused KDA decode
- [`5a09ba9054f5f63fe8966f598569e0191d7f1839`](https://github.com/zzzzzz198/vllm-ascend/commit/5a09ba9054f5f63fe8966f598569e0191d7f1839) fix: preserve FP32 ReplaySSM commit caches in Fused KDA
- [`0a9f80507627fc52ab2203e78536ec73512c97d7`](https://github.com/zzzzzz198/vllm-ascend/commit/0a9f80507627fc52ab2203e78536ec73512c97d7) test: update Fused KDA reference for main ReplaySSM records

### MegaMhc · mHC Post/Pre

集成提交 `8cdba266f076b18159f74febd4d99cab6e57d227`

共同祖先 `853b56805be67af5fc48e187ef11980d8d559aed`

- [`c36bd92dab80020862b98a2283f3a5556d6e8f62`](https://github.com/zzzzzz198/vllm-ascend/commit/c36bd92dab80020862b98a2283f3a5556d6e8f62) feat: fuse GLM MHC post and pre on A5
- [`5fe97ac758986bda9a59fbb0d5afefe8ca4cdb53`](https://github.com/zzzzzz198/vllm-ascend/commit/5fe97ac758986bda9a59fbb0d5afefe8ca4cdb53) perf: cache MegaMhc norm weights and harden checks
- [`5e072880fa5b1e7a0cfa569b09d73d95c22f4e26`](https://github.com/zzzzzz198/vllm-ascend/commit/5e072880fa5b1e7a0cfa569b09d73d95c22f4e26) perf: adopt fused MegaMhc Sinkhorn
- [`1d7dc96ba9d4e0fdb136d98605000bf7f5866006`](https://github.com/zzzzzz198/vllm-ascend/commit/1d7dc96ba9d4e0fdb136d98605000bf7f5866006) refactor: simplify MegaMhc weight finalization

### QSFA · packed FP8 C8

集成提交 `d7fdb47dce25f44494bcdca769e13fd13f7e3385`

共同祖先 `1b7ffd302d959dfe713dc6aae053e15ed2887d05`

- [`6ba28ba910bb0eeb45bbdf43e72b776decdbef2c`](https://github.com/lijiahang226/vllm-ascend/commit/6ba28ba910bb0eeb45bbdf43e72b776decdbef2c) perf: accelerate packed FP8 QSFA for GLM-5.3-Flash with TileLang
- [`d5a2bec3aad2cbb687625a009a9c3697f0d772b7`](https://github.com/lijiahang226/vllm-ascend/commit/d5a2bec3aad2cbb687625a009a9c3697f0d772b7) perf: support packed QSFA during piecewise PCP prefill
- [`48e0c62f8fc1f5984284e5fd2d09933c99cf1999`](https://github.com/lijiahang226/vllm-ascend/commit/48e0c62f8fc1f5984284e5fd2d09933c99cf1999) test: exercise packed QSFA at the piecewise MLA graph break
- [`babb3a8bc4c66fad9d1cce7b5a30e3c2e77c5505`](https://github.com/lijiahang226/vllm-ascend/commit/babb3a8bc4c66fad9d1cce7b5a30e3c2e77c5505) test: check packed QSFA layouts against the SFA cache contract
- [`41f52c0ea2e834177032d6f5f4d5c21a16cc03ec`](https://github.com/lijiahang226/vllm-ascend/commit/41f52c0ea2e834177032d6f5f4d5c21a16cc03ec) refactor: distinguish QSFA compile-time parameters from runtime inputs
- [`2b2636c913da16500359924319477a37fa455292`](https://github.com/lijiahang226/vllm-ascend/commit/2b2636c913da16500359924319477a37fa455292) test: group QSFA kernel cache lookup with operator dispatch
- [`1e63598653800fe6a21628f1459d4b3cb3fff724`](https://github.com/lijiahang226/vllm-ascend/commit/1e63598653800fe6a21628f1459d4b3cb3fff724) test: simplify QSFA coverage and reuse test inputs
- [`086a28cd290ace4c28cfafc9c627519f8272056e`](https://github.com/lijiahang226/vllm-ascend/commit/086a28cd290ace4c28cfafc9c627519f8272056e) test: streamline QSFA dispatch and integration tests
- [`7bd6264b4f976a595b099de9c1f08c8abd2d5202`](https://github.com/lijiahang226/vllm-ascend/commit/7bd6264b4f976a595b099de9c1f08c8abd2d5202) test: exercise QSFA on GLM prefill and decode configurations
