# 第五臂 BLCA fold 0 重训验收报告（2026-12-02）

范围：BLCA fold 0，第五臂 `miib_full_query`，从头重训四次（初始化种子 3、3、17、29）。
只读患者数据与训练产物，未读 outer test，未启动其他折或癌种。

---

## 0. 结论（一句话）

**第五臂的重复性问题已在真实患者数据上解决：同种子两次独立运行逐位一致（0 处差异）。
但"末轮 C 接近 0.702060"这一验收条件不成立——四次末轮 C 为 0.659271 / 0.659271 /
0.593502 / 0.572900，全部低于预设门槛 0.68。**

---

## 1. 验收条件与结果

| 验收条件 | 结果 | 证据 |
|---|---|---|
| 同种子两次独立运行逐位一致 | **通过** | 48 权重张量 + 2 头张量 + 77 行逐患者预测 + 30 轮 SSL loss + 30 轮 probe NLL，**0 处差异** |
| 四次末轮 C ≥ 0.68 | **未通过** | 0.659271 / 0.659271 / 0.593502 / 0.572900 |
| 每次低分结果保留、单独列示 | 已执行 | 四次全部保留，见 `results/miib_arm5_retrain_20261202.json` |

**逐位一致性的比对范围**（`seed3_run1` vs `seed3_run2`，两个独立进程）：

```
checkpoint_last.pt  model_state   48 个张量   0 个不同
checkpoint_last.pt  probe_state    2 个张量   0 个不同
checkpoint_last.pt  全部张量      54 个      0 个不同
val_predictions_last.csv          77 行      最大绝对差 0.0
log miib_ssl        30 轮 loss    md5 一致
log miib_probe      30 轮 nll     md5 一致
```

---

## 2. 四次运行结果

| # | 运行 | 初始化种子 | 协议种子 | 末轮 C | 末轮 NLL | 最高轮 C | 最高轮 epoch | ≥0.68 |
|---|---|---|---|---|---|---|---|---|
| 1 | `seed3_run1` | 3 | 3 | **0.659271** | 0.906706 | 0.670365 | 3 | 否 |
| 2 | `seed3_run2` | 3 | 3 | **0.659271** | 0.906706 | 0.670365 | 3 | 否 |
| 3 | `seed17_run3` | 17 | 3 | **0.593502** | 0.935519 | 0.593502 | 30 | 否 |
| 4 | `seed29_run4` | 29 | 3 | **0.572900** | 0.894807 | 0.591918 | 10 | 否 |

协议种子固定为 3，所以 donor 划分（8 名）、训练子集（295 名）、批次顺序与 patch 抽样在四次中
完全一致，只有随机初始化不同。这是"换初始化"实验的正确设计：若改协议种子，训练队列本身就会变。

四次运行共同的报告元数据：`protocol = blca_fold0_full_dense_patientwise_v3`、
`loss_version = patientwise_clamped_discrete_v1`、`selection = prespecified_last`、
`epochs_completed = 30`、`optimizer_steps = 420`、`updated_parameter_tensors = 2`、
`train_fit_patients = 295`、`donor_patients = 8`、`test_evaluated = False`。

---

## 3. 输入侧：与归档 0.702060 完全一致（无队列错配）

| 项 | 归档 0.702060 | 本轮四次运行 |
|---|---|---|
| `cohort_input_sha256` | `c9cb7ce5…` | `c9cb7ce5…`（一致） |
| `order_sha256`（train/val） | `49495d4e…` / `a6b5fdc2…` | 同上（一致） |
| `path_dim` / `rna_dim` | 1024 / 17025 | 同上（一致） |
| manifest SHA256 | `18d078ae…` | `18d078ae…`（一致） |
| 输入文件数 | 384 | 384，**逐文件哈希全同** |
| 划分 | 303 train / 77 val | 303 train / 77 val |

归档 plan 记录的 manifest 路径是 `/data1/decur_runs/PARITY_DCT_FOLD0/manifest.csv`，
本轮是 `/data1/decur_runs/MULTICANCER_5FOLD_INPUTS/blca_fold0/manifest.csv`。
**两者是同一份文件**（SHA256 均为 `18d078ae…`），只是路径不同。

**特征来源是 UNI v1，不是 UNI2-h。** manifest 的 `wsi_pt` 列指向
`/data/CPathPatchFeature/blca/uni/pt_files/`，实测 .pt 为 `[28554, 1024]` float32，
即 UNI v1 ViT-L/16。UNI2-h 队列（train 304 / val 76）从未参与本轮任何一次实验，
它只以划分名的形式出现在 `DCT_PARITY_PROTOCOL.md` 与 `SCORE_SANITY_REVIEW_20261116.md`。

归档 plan 的 `miib_settings` 没有记录注意力口径；本轮 plan 记录了
`attention` / `attention_precision` / `attention_backend` 三项，因此两种口径在 plan 中可区分。

---

## 4. 实现：显式 float32 注意力

`comparison_miib.py` 用 `ExplicitMultiheadAttention` 替换了 `nn.MultiheadAttention`。

**为什么可以只算 CLS 行。** 原模型只读 `attended[:, 0]`，其余 query 行既不影响结果也不携带
梯度，因此只计算 CLS 行在数学上与稠密形式完全等价。这把 O(L²) 变成 O(L)：
4096 病理 token + 17 RNA token 下峰值分配仅 0.25 GiB。

**数值等价性。** 与 `nn.MultiheadAttention` 逐元素比对（CLS 行）：

| 序列长度 | 最大绝对差 | 相对差 |
|---|---|---|
| 17 | 5.960e-08 | 1.805e-07 |
| 129 | 3.912e-08 | 2.677e-07 |
| 1024 | 3.353e-08 | 4.860e-07 |

即 float32 舍入级差异。

**算子确认（profiler 实测，真实形状 4097 token × 1024）：**

```
FlashAttention / SDPA kernels: NONE
  aten::bmm / aten::matmul / aten::softmax / aten::linear / aten::addmm
```

完全没有注意力后端调度，反向走标准 cuBLAS 归约。真实形状下反向梯度逐位一致。

---

## 5. 运行环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5090，sm_120，32607 MiB |
| 解释器 | `/data1/venv_cu128/bin/python`（Python 3.12.4） |
| torch | 2.8.0+cu128（CUDA build 12.8，cuDNN 91002） |
| 驱动 | 570.86.10 |
| 确定性 | `torch.use_deterministic_algorithms(True, warn_only=False)` |
| 环境变量 | `PYTHONHASHSEED=0`、`CUBLAS_WORKSPACE_CONFIG=:4096:8` |
| TF32 | matmul 与 cuDNN 均关闭（`comparison_fold0.py:458`） |

**`CUBLAS_WORKSPACE_CONFIG=:4096:8` 是必需的，不是可选的。** 实测：不设置它，
FP32 的 `torch.matmul` 会直接抛
`RuntimeError: Deterministic behavior was enabled ... this operation is not deterministic because it uses CuBLAS`。
运行脚本已导出该变量，任何手工执行都必须带上，否则直接中止。

---

## 6. 与归档 0.702060 的关系（必须说清）

**0.702060 无法通过重训复现**，理由已完整定位：

1. 它是宽松模式 + FlashAttention + 特定随机轨迹的产物。
2. 切到严格模式 → 0.616482（新轨迹）。
3. 切到显式 fp32 注意力 → 0.659271 / 0.593502 / 0.572900（三个新轨迹）。
4. **曲线形态也不同**：归档那次是平台型，epoch 2~30 稳定在 0.700~0.722：

```
归档 30 轮 C：0.6038 0.7060 0.7116 0.7147 0.7163 0.7147 0.7132 0.7147 0.7147
              0.7163 0.7219 0.7163 ... 0.7021（epoch 30）
```

其余全部是震荡型（带宽约 0.05 的无规律抖动），例如 FP32 seed3：

```
0.5832 0.6537 0.6704 ... 0.6347 0.6521 0.6403 0.6323 0.6593（epoch 30）
```

平台与震荡是同一配置的不同行为模式。因此"重训接近 0.702060"不是一个可达成的目标，
除非复现那条特定随机轨迹。

**C 的分辨率是 1/631**（1261 个可比较对的一半），五次实验的 C 值精确分数：

| 实验 | C | 精确分数 |
|---|---|---|
| 归档宽松 | 0.702060 | 443/631 |
| 旧宽松（队列） | 0.659271 | 416/631 |
| FP32 seed 3 | 0.659271 | 416/631 |
| 旧严格 | 0.616482 | 389/631 |
| FP32 seed 17 | 0.593502 | 375/631 |
| FP32 seed 29 | 0.572900 | 362/631 |

FP32 seed3 与旧宽松队列末轮相同（416/631）是巧合，不是同一次运行：两者的逐患者 risk
77/77 行全部不同（FP32 首位 `-2.8817` vs 旧宽松 `-2.9635`），SSL 第 1 轮 loss 也不同
（`-1.021600` vs `-1.022625`）。

---

## 7. 对 0.68 门槛的判断

**该门槛对 FP32 轨迹不成立。** 在完全相同的输入（UNI v1、77 人、同一协议）下，
五次实验的末轮 C 落在 0.572900 ~ 0.702060，跨度 0.129。
只有归档那一次宽松运行达到了 0.68，而它的曲线形态在其余任何一次都未重现。

同时，**第五臂对初始化敏感**：在可复现的前提下，换初始化种子使末轮 C 从 0.659271
降到 0.593502 和 0.572900，即 0.086 的初始化敏感度。这个量在旧宽松模式下是无法测量的，
因为同种子重复本身就给出 0.119 的假波动。

**建议的报告口径**：把 0.68 作为预先声明的门槛保留并如实报告未达标，同时给出完整分布：
该配置在 UNI v1 / fold 0 77 人上的确定性值为 seed3 = 0.659271、seed17 = 0.593502、
seed29 = 0.572900，初始化敏感度 0.086。不要用单一门槛掩盖分布，也不要把 0.702060
当作该配置的可引用值。

---

## 8. 旧宽松模式与新模式的对照分解

| | 同种子重复 | 换初始化 |
|---|---|---|
| 旧 FlashAttention（宽松） | 差 0.119（假象，非初始化效应） | 无法测量，被同种子波动污染 |
| 新 FP32 注意力（严格） | 差 0.000（真实确定性） | 差 0.086（真实初始化敏感度） |

旧模式下"同种子重复"与"换初始化"无法区分；新模式下两者被干净地分开。
这正是本轮实现要达到的目的。

---

## 9. 范围与限制

- 单折（BLCA fold 0）验证折上的 Harrell C，**不是独立测试估计，也不是多折估计**。
- 这 77 名患者已反复参与选轮、选阈值和口径判断，属开发集。
- 未读 outer test（`test_evaluated: false`）。
- 未启动其他折或癌种。
- 未评估第 6–9 读出臂。`MIIB_CHECKPOINT_READOUT_RUNBOOK.md` 记录了那两道闸的机制与修复方案，
  其中第 5 臂复现闸需要归档注意力口径，不能与本报告的新口径混用。

---

## 10. 产物

| 路径 | 内容 |
|---|---|
| `results/miib_arm5_retrain_20261202.json` | 四次运行的验收汇总（逐位一致性判定、门槛判定） |
| `results/miib_arm5_curves_20261202.png` | 六条验证轨迹对比图（★末轮，○最高轮） |
| `scripts/run_miib_arm5_retrain.sh` | 四次重训调度脚本 |
| `scripts/check_miib_arm5_retrain.py` | 验收脚本（只读报告，不删除、不重训） |
| `scripts/plot_miib_arm5_curves.py` | 曲线图脚本 |
| `test_miib_arm5_attention.py` | 7 项专项测试 |
| `/data1/decur_runs/ARM5_RETRAIN_20261202/` | 四次运行的 plan、日志、checkpoint、report、逐患者预测 |
