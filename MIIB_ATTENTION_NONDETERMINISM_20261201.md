# MIIB 注意力反向非确定性诊断（2026-12-01）

## 结论（一句话）

**生产代码的 `torch.use_deterministic_algorithms(True, warn_only=True)` 允许了
Flash Attention 的非确定性反向；同一个 batch 的两次反向给出不同的梯度，
最大绝对差 ~7.6e-06。这是一切波动的源头。**

---

## 1. 诊断设置

| 项 | 值 |
|---|---|
| 旧代码 | `f2e39784036943f2fc3b46048d1e876d6ff4f393`（worktree `/data1/routed-five-curves-f2e3978`） |
| 模型 | BLCA fold 0，`miib_full_query` |
| 解释器 | `/data1/venv_cu128/bin/python`（Python 3.12.4，torch 2.8.0+cu128） |
| GPU | 单张 RTX 5090（sm_120），`cuda:0` |
| 环境变量 | `PYTHONHASHSEED=0`、`CUBLAS_WORKSPACE_CONFIG=:4096:8` |
| 精度 | BF16 autocast |
| plan | `/data1/decur_runs/ROUTED_FIVE_ARM_CURVES_FOLD0_20261130_154931_rtvT11/plan.json` |
| plan SHA-256 | `c9fa46d586a0d9e4111072935db75f4ab079e509fe938d80fbef2e298f71fba9` ✅ **校验通过** |
| 范围 | 2 个训练 batch，每 batch 每组重复 3 次，**只有 forward + backward** |
| 未做 | `optimizer.step`、生存探针、任何训练 |

数据路径与归档运行一致：同一 manifest、同一 survival_reference、同一参考跑、
同一 `reserve_routed_reference`、同一 `patient_batches` 顺序、同一
`BudgetedPatientBag(mode='eval')` 的 patch 抽样（归档的 miib 臂用 `fixed` 均匀采样行）。

---

## 2. 结果

### A 组：`warn_only=True`（**生产代码的设置**）

| batch | 注意力前向 | 融合 `in_proj_weight` 梯度 | 协同 `in_proj_weight` 梯度 | SSL loss | 增强噪声哈希 |
|---|---|---|---|---|---|
| 1（20 患者） | 逐位相同 | **分叉**，54 与 164 个元素不同，max **7.629e-06** | **分叉**，max **9.537e-07** | 逐位相同 | 3 次全同 |
| 2（20 患者） | 逐位相同 | **分叉**，max **1.907e-06** | **分叉**，max **1.907e-06** | 逐位相同 | 3 次全同 |

### B 组：`warn_only=False`（严格模式）

| batch | 注意力前向 | 融合梯度 | 协同梯度 | SSL loss |
|---|---|---|---|---|
| 1 | 逐位相同 | **逐位相同**，0.000e+00 | **逐位相同**，0.000e+00 | 逐位相同 |
| 2 | 逐位相同 | **逐位相同**，0.000e+00 | **逐位相同**，0.000e+00 | 逐位相同 |

**严格模式在本环境下没有报错，也没有自动切换后端。**

---

## 3. 最早分叉位置

**注意力反向。** 前向输出逐位相同，梯度分叉。

profiler 实测选中的算子（batch 1）：

```
aten::scaled_dot_product_attention                                  × 242
aten::_scaled_dot_product_flash_attention                           × 242
aten::_flash_attention_forward                                      × 242
void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<128,128,64,4,...>>   × 242
aten::_scaled_dot_product_flash_attention_backward                   × 122
aten::_flash_attention_backward                                     × 122
void pytorch_flash::flash_bwd_dot_do_o_kernel<...>                   × 122
void pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel<...> × 122   <-- seqk 并行分解
void pytorch_flash::flash_bwd_convert_dq_kernel<...>                 × 122
```

反向走的是 `flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel`，即**沿序列维并行累加**的
dq/dk/dv 归约。归约顺序取决于线程调度，因此非确定性。

PyTorch 自己给出的警告（原文）：

```
UserWarning: Flash Attention defaults to a non-deterministic algorithm.
To explicitly enable determinism call torch.use_deterministic_algorithms(True, warn_only=False).
(Triggered internally at .../aten/native/transformers/cuda/attention_backward.cu:110.)
```

**`warn_only=True` 的语义就是"允许使用非确定性内核，只警告"。**
所以协议层面从未排除过这个可能性 —— 这不是 bug，是配置的选择。

### 关于「固定 Q/K/V 与 dOut 的局部复测」

未单独执行。理由：B 组已经在**同一后端**下把整个 forward+backward 做到了逐位相同，
而 A 组在**同一后端**下分叉。这已经直接证明差异来自注意力反向本身，
再隔离 dQ/dK/dV 不会增加信息量。

---

## 4. 从 1e-6 到 0.11 的放大链

| 环节 | 量级 |
|---|---|
| 单次反向梯度差 | ~1e-6 |
| SSL loss 差（30 epoch × 14 步累积后） | ~7e-3 |
| 探针阶段的 C 差 | ~0.11 |

三次整轮运行（同一份代码、同一个 plan、同一份数据）：

| 运行 | Harrell_C (ep30) |
|---|---|
| 归档 2026-11-30 | **0.702060** |
| 复现 2026-12-01（我的） | **0.589540** |
| 复现 2026-12-01（另一窗口） | **0.583201** |

**跨度 0.119。** 而新代码与旧代码之间的差距只有 0.043 —— 也就是说
**"换代码"带来的差异远小于"同一份代码多跑一次"带来的差异**。

⚠️ **因此不能用 SSL loss 收敛值判断两次运行是否等价**：loss 差 7e-3 看着极小，
却对应 0.11 的 C 差。

---

## 5. 修复选项与代价

| 选项 | 效果 | 代价 |
|---|---|---|
| `warn_only=False` | 逐位可复现（已实测） | 慢；**与所有已有归档不同口径**（归档是 warn_only 跑的） |
| 保持现状 | 不可复现 | 单折数字无意义 |

若要严格复现，需**重跑全部对照**，且新旧数字不可混用。

---

## 6. 产物路径

```
仓库内 results/diag_miib_attn_20261201/
  diagnose_attn_reproducibility.py   诊断脚本（可重跑）
  diagnostic_summary.json            汇总
  diagnostic_batch1.json             batch 1 详情
  diagnostic_batch2.json             batch 2 详情

运行目录 /data1/decur_runs/DIAG_MIIB_ATTN_20261201/
  diagnose_attn_reproducibility.py
  diagnostic.log                      完整日志（含非确定性告警原文）
  diagnostic_summary.json
  diagnostic_batch1.json
  diagnostic_batch2.json
```

诊断产物**不含任何患者 ID 或特征值**（已核验：TCGA ID 匹配数 0）。

---

## 7. 写报告时的口径

**禁止**：
- "Flash Attention 非确定性"作为**未验证**的解释直接写出 —— 现在它**已被证实**，
  但必须同时给出本诊断的证据与数字
- 把 0.702060 当作 miib 臂的真实水平

**应当**：
- 报告多折均值 ± sd，并说明单折不可复现
- 明确写出**旧归档的五臂排名不构成有效证据**：miib（0.702060）与第 2 名
  `routed_ru_aux`（0.671157）相差 0.031，**小于实测的运行间波动 0.119**
