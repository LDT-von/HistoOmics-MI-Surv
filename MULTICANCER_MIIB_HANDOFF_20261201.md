# 多癌种五折 · MIIB Full-Query 单臂 —— 交接文档

**日期**：2026-12-01
**仓库**：`/data1/MDeCUR-Surv-ldt`
**当前 HEAD**：`126d3f9`（`main`，已提交，未推送）
**本批唯一目标**：**只跑 `miib_full_query` 一个臂**，覆盖 5 个癌种 × 5 折 = 25 折

---

## 0. 一句话现状

队列**正在运行**，2 worker 并行。BLCA 已完成 4/5 折（fold4 与 KIRC fold0 在跑）。
全部 25 折预计 **再 10-13 小时**完成。
**不要重启队列，除非它真的死了。**

### 实测耗时（2026-12-01）

| 阶段 | 每折 |
|---|---|
| 参考跑（30 epoch，旧 parity 基线） | ~25 分钟 |
| `miib_full_query` 臂（30 SSL + 30 探针） | ~36 分钟（SSL 占 35 分钟） |
| **单折合计** | **~61 分钟** |

25 折 ÷ 2 并行 ≈ **13 小时**。已完成的折会跳过（`summary.json` 存在即跳过）。

### 已有结果（BLCA 5 折全部完成，`miib_full_query` 第 30 轮 prespecified）

| 折 | Harrell_C | NLL |
|---|---|---|
| fold0 | 0.6593 | 0.9124 |
| fold1 | 0.6971 | 0.8995 |
| fold2 | 0.6205 | 0.8688 |
| fold3 | 0.6066 | 0.7305 |
| fold4 | 0.6557 | 0.8664 |
| **mean ± sd** | **0.6478 ± 0.0356** | **0.8555 ± 0.0726** |

KIRC fold0 已完成：C = 0.7725，NLL = 0.6155。

⚠️ 这**低于**旧归档里 BLCA fold0 的 0.7021。**已用决定性实验查清**。

用旧提交 `f2e3978` 的 worktree + **旧代码**重建 plan，得到
`c9fa46d586a0d9e4111072935db75f4ab079e509fe938d80fbef2e298f71fba9`，
**与旧归档 plan 逐位一致**（`sha256sum` 双侧核对），再用这份代码重跑同一个 miib 臂：

| 运行 | 代码 | plan | **Harrell_C (ep30)** |
|---|---|---|---|
| 旧归档 11-30 | 旧 | `c9fa46d5…` ✅ | **0.702060** |
| **复现 12-01** | **旧（同一份）** | `c9fa46d5…` ✅ | **0.589540** |
| 新队列 12-01 | 新 | `7e0dbabd…` | **0.659271** |

**同一份代码跑出 0.702060 与 0.589540，差 0.113——比新旧代码之间的差距（0.043）还大。**

所以**差异不是代码、不是数据、不是 plan、不是种子、不是单步算子的非确定性、
也不是臂间依赖**（miib 的 `stage0_sha256 = None`，完全独立）。
详见 §7.0，那里有完整的逐项排除表。

**这正是必须做 5 折的原因：单折数字的运行间波动可达 0.11，
所以任何"某臂更好"的结论都必须看多折均值（并报告 sd），
且差距小于 0.10 的臂间比较在单折甚至 5 折上都无法判定。**

⚠️ **旧归档「miib 排第 1，C=0.7021」这个排名建立在一次特定运行上**，
它与第 2 名 `routed_ru_aux`（0.6711）的差距**小于运行间波动，不构成有效证据**。
写报告时必须按这个口径重新表述。

> 旧 plan 与新 plan 的 `plan_sha256` 不同，差异**仅**来自：
> 路径变更（同一份 manifest 内容）、新增的 `cohort` / `inputs.file_sha256` 记录字段、
> 以及 `comparison_fold0.py` 的源码哈希（§8.3 的 PROTOCOL 推导改动）。
> **没有任何协议参数差异**。

---

## 1. 任务边界（最重要的一条）

| 项 | 内容 |
|---|---|
| **要跑** | `miib_full_query` **仅此一个臂**，5 癌种 × 5 折 |
| **不要跑** | `routed_ru_nll` / `routed_ru_aux` / `routed_s_nll` / `routed_s_miib` / `stage0` |
| **为什么要这个臂** | BLCA fold0 的 5 臂对照（`results/routed_five_arm_curves_fold0_20261130.json`）在 prespecified 第 30 轮的排名： |

| 排名 | 臂 | Harrell_C | NLL |
|---|---|---|---|
| **1** | **`miib_full_query`** | **0.702060** | 0.886196 |
| 2 | `routed_ru_aux` | 0.671157 | 1.937000 |
| 3 | `routed_s_miib` | 0.647385 | 0.835400 |
| 4 | `routed_s_nll` | 0.583994 | 0.888500 |
| 5 | `routed_ru_nll` | 0.577655 | 2.506000 |

> ⚠️ 这个排名来自 **BLCA fold0 单折**。其它癌种上 miib 是否仍最强**没有验证**。
> 所以这批是**跨癌种泛化性检验**，不是臂间比较。报告里必须这么写。

`miib_full_query` 是**完全独立**的臂：从随机权重开始 → 30 epoch 自监督预训练 →
冻结融合编码器 → 30 epoch 线性生存探针。它**不消费** stage0 或任何 routed 臂的产物
（已验证 `report.json` 里 `stage0_sha256 = None`）。

---

## 2. 癌种与折

| 癌种 | 唯一患者 | 事件数 | train/val（各折） | 事件数 train/val | 特征目录 |
|---|---|---|---|---|---|
| `blca` | 380 | 128 | 303-305 / 75-77 | 101-105 / 23-27 | `/data/CPathPatchFeature/blca/uni/pt_files` |
| `kirc` | 488 | 114 | 390-391 / 97-98 | 91-92 / 22-23 | `.../kirc/uni/pt_files` |
| `luad` | 457 | 132 | 365-366 / 91-92 | 105-107 / 25-27 | `.../luad/uni/pt_files` |
| `hnsc` | 436 | 140 | 348-350 / 86-88 | 112 / 28 | `.../hnsc/uni/pt_files` |
| `skcm` | 388 | 165 | 310-311 / 77-78 | 131-133 / 32-34 | `.../skcm/uni/pt_files` |

> HNSC 是 436 而非 437，因为 `TCGA-CV-6962` 的特征文件损坏而被显式排除（见 §8.2）。
> LUAD 少 1 人是因为 `TCGA-55-8207` 没有任何缓存 patch 特征（`--drop-patients-without-features`）。

**输入清单**已全部建好并预检通过（25/25）：
`/data1/decur_runs/MULTICANCER_5FOLD_INPUTS/<cancer>_fold<N>/`
含 `manifest.csv` / `survival_reference.csv` / `genes.txt` / `metadata.json` / `rna/`

**运行根目录**：`/data1/decur_runs/MULTICANCER_5FOLD_RUNS/<cancer>_fold<N>/`

---

## 3. 怎么监控（只读，安全）

```bash
PY=/data1/venv_cu128/bin/python

# 实时监控（队列状态 + 参考跑进度 + miib SSL/探针阶段 + 已完成折的分数）
$PY /data1/MDeCUR-Surv-ldt/scripts/monitor_multicancer_fivefold.py

# 队列日志
cat /data1/decur_runs/MULTICANCER_5FOLD_RUNS/logs/queue.log

# 某折的 miib 逐轮日志
grep '"stage"' /data1/decur_runs/MULTICANCER_5FOLD_RUNS/blca_fold0/miib_full_query.log | tail -5
```

`monitor_multicancer_fivefold.py` **只读文件**，不碰运行中的任务。

### miib 日志的三种行

```json
{"stage": "miib_ssl", "epoch": 13, "batches": 14, "loss": -1.638}
{"stage": "miib_probe", "epoch": 30, "batches": 14, "nll": 0.747}
{"stage": "supervised_validation", "model": "miib_full_query", "epoch": 30, "Harrell_C": 0.702, "NLL": 0.886}
```

**只有第三种是最终成绩**。第一行是 SSL 预训练（loss 越负越好，与 C 无关），
第二行是探针训练（nll）。

---

## 4. 怎么启动 / 续跑

队列**可断点续跑**：已有 `summary.json` 的折自动跳过。

```bash
cd /data1/MDeCUR-Surv-ldt
nohup bash scripts/run_multicancer_fivefold_queue.sh --workers 2 \
  > /data1/decur_runs/MULTICANCER_5FOLD_QUEUE.log 2>&1 &
```

- `--workers 2` → 2 进程共享 `cuda:0`（单卡；瓶颈在 CPU 侧读 patch，不是 GPU）
- `--dry-run` → 只列任务不执行
- 环境变量可覆盖：`CANCERS` / `FOLDS` / `ROOT` / `DEVICE` / `PY`

**单折手工跑**：
```bash
bash scripts/run_multicancer_fivefold_miib.sh <cancer> <fold> [output_root]
```

**跑完汇总**：
```bash
$PY scripts/summarize_multicancer_miib.py \
  --root /data1/decur_runs/MULTICANCER_5FOLD_RUNS \
  --out results/multicancer_miib_summary_20261201.csv
```
产出 `summary.csv`（每折）、`summary_curves.csv`（逐轮曲线）、`summary.summary.json`（按癌种 mean±std）。

---

## 5. 关键脚本清单

| 脚本 | 作用 |
|---|---|
| `scripts/run_multicancer_fivefold_queue.sh` | 25 折队列，2 worker，可续跑 |
| `scripts/run_multicancer_fivefold_miib.sh` | 单折：参考跑 → plan → miib 臂 → 汇总 |
| `scripts/summarize_multicancer_miib.py` | 单臂专用聚合器（通用 summary 拒绝单臂） |
| `scripts/monitor_multicancer_fivefold.py` | 只读监控 |
| `scripts/check_multicancer_fivefold_inputs.py` | 25 折输入预检，不训练 |
| `scripts/build_multicancer_fivefold_inputs.sh` | 重建 25 折输入清单 |
| `scripts/build_parity_manifest.py` | 清单构建器（有多癌种数据兼容修复） |

---

## 6. 环境

| 项 | 值 |
|---|---|
| 解释器 | `/data1/venv_cu128/bin/python`（torch 2.8.0+cu128，唯一支持 RTX 5090 / sm_120） |
| GPU | 单张 RTX 5090，33.7 GB，CUDA 12.8 |
| `PYTHONHASHSEED` | `0`（脚本内已设） |
| `CUBLAS_WORKSPACE_CONFIG` | `:4096:8`（脚本内已设） |
| 设备 | `cuda:0` |

⚠️ **不要用 conda 里那个 python**（torch 2.6.0+cu124 只到 sm_90，在 5090 上报
`no kernel image is available for execution on the device`）。

---

## 7. 四条已知偏差（写报告时必须交代）

### 7.0 同一份代码同一份输入会产出不同的分数（最重要的一条）

⚠️ **这是本批最重要的发现。同一份代码 + 同一个 plan + 同一份数据，
BLCA fold0 的 Harrell_C 可以从 0.59 摆到 0.70。**

**决定性实验（2026-12-01 完成）**：

用旧提交 `f2e3978` 的 worktree + **旧代码**重建 plan，得到
`c9fa46d586a0d9e4111072935db75f4ab079e509fe938d80fbef2e298f71fba9`，
**与旧归档 plan 逐位一致**（`sha256sum` 双侧核对），再用这份代码重跑同一个 miib 臂：

| 运行 | 代码 | plan | SSL ep1 | SSL ep30 | **Harrell_C (ep30)** | NLL |
|---|---|---|---|---|---|---|
| 旧归档 11-30 | 旧 | `c9fa46d5…` ✅ | -1.0222974430 | -1.6897546881 | **0.702060** | 0.886196 |
| **复现 12-01** | **旧（同一份）** | `c9fa46d5…` ✅ | -1.0243027352 | -1.6826487881 | **0.589540** | 0.922620 |
| 新队列 12-01 | 新 | `7e0dbabd…` | -1.0243995553 | -1.6896200564 | **0.659271** | 0.912397 |

**同一份代码跑出 0.702060 与 0.589540，差 0.113——比新旧代码之间的差距（0.043）还大。**

逐项核对结论（全部排除）：

| 核对项 | 结果 |
|---|---|
| 35 个模块源码哈希 | 34 个完全一致；唯一不同的 `comparison_fold0` **只改 protocol 推导与汇总，无训练逻辑改动** |
| manifest / survival_reference / 380 个 RNA npy | **逐字节一致** |
| bin_edges / path_dim / rna_dim / settings / miib_settings | **全部一致** |
| 患者划分 / 事件数 / 抽样哈希 / 调度哈希 | **全部一致** |
| 权重初始化（两个独立进程） | **逐位相同** |
| SSL 单步（同进程 / 跨进程 / 4 进程并发） | **逐位相同**，极差 0.000e+00 |
| miib 是否依赖其它臂 | **不依赖**：`stage0_sha256 = None`，4 个 routed 臂才有 `f8fc12fc…` |

**所以差异不是代码、不是数据、不是 plan、不是种子、不是单步算子的非确定性、
也不是臂间依赖。**

**观察到的规律**：机器在 **2026-12-01 02:32 重启过**，而旧归档跑在 11-30 20:19（重启前）。
三条 SSL 曲线的统计：

| 对比 | 平均绝对差 | 最大差 |
|---|---|---|
| 复现 vs 新队列（**同一天、同环境**） | 7.8e-3 | 2.3e-2 |
| 复现 vs 旧归档（**跨重启**） | 3.6e-2 | 1.8e-1 |

**同一天的两条曲线几乎重合，跨重启的那条明显分岔（4.6 倍）。**

⚠️ **但 SSL loss 的差异极小（ep30 三次差 7e-3），最终 C 却差 0.113** ——
说明**探针阶段对极小的特征差异高度敏感**，一个几乎不可察的自监督损失差异
会放大成 0.11 的 C 差异。**SSL loss 收敛值不能用来判断两次运行是否等价。**

**含义（写报告必须交代）**：
- **单折数字完全不可复现**，波动量级可达 **0.11**，不是 0.04
- 任何结论必须基于**多折均值**，且必须报告 sd
- 臂间比较若差距 < 0.10，**在单折甚至 5 折上都无法判定**
- ⚠️ **旧归档「miib 排第 1，C=0.7021」这个排名建立在一次特定运行上**，
  差距 0.7021 vs 0.6711（第 2 名 `routed_ru_aux`）**小于运行间波动，
  该排名不构成有效证据**。写报告时必须按这个口径重新表述
- **本批 25 折的价值在于给出均值和方差，而不是单折数字**

> ⚠️ 曾经的错误结论（**都已被实测推翻，不要再用**）：
> ① "Flash Attention 非确定性"——合成张量上的 SSL 单步在同进程、跨进程、并发下都逐位相同。
> ② "新旧代码不同"——旧代码重建的 plan 与旧归档逐位一致，且同代码复现出的 C 差距更大。
> ③ "miib 依赖其它臂"——`stage0_sha256 = None`，miib 完全独立。

### 7.1 RNA 输入侧转导泄漏
   上游 `*_rna_inter.csv` 的 z-score 是在**全队列矩阵**上拟合的，包含验证折样本。
   实测：全矩阵逐行均值≈0 的基因 6134/17025，而仅用 train(303) 拟合时是 **0/17025**。
   处理顺序是"先按观测子集 z-score、后常数插补"（2845 个基因是截断型，16.7%，
   平均每行 28.5% 的列填了常数）。`rna_scale_policy='none'` 意味着原始 z-score
   直接进模型，泄漏原样传导。
   **这是输入侧泄漏，不是标签泄漏**；5 臂共用同一输入，不影响臂间排序；
   **不要把跨癌种的绝对 C 值直接横向比较**，只做癌种内比较。

### 7.2 KIRC / HNSC / SKCM 的 patch 预算只够一半

KIRC / HNSC / SKCM 每张切片只有 2048 个 patch，协议预算是 4096。
`select_patch_rows` 取 `min(4096, total)` = 2048，**不足部分零填充**（常数向量）。
BLCA / LUAD 是全量（6493-29195）。

### 7.3 单视图，不是双视图

用的是 `--path-views single_view`：每张切片一行 patch 特征配一个 bag，
强制关闭所有辅助项，`encoder_status='unverified'`。
本机 `/data` 下**没有任何原始 WSI**（.svs/.ndpi）。
BLCA 另有 `chief`(768维) / `gigap`(1536维) / `r50`(1024维) 三套特征，
**其它四个癌种没有**。

---

## 8. 这批做过的真实缺陷修复（已提交，勿回退）

### 8.1 `train_pathway_parity.py` 单患者尾批崩溃

**现象**：`TypeError: expected np.ndarray (got numpy.float64)`
**根因**：训练人数 mod batch_size = 1 时，尾批只有 1 人。用 torch 张量索引 numpy 数组
会**退化成标量**（`values[torch.arange(1)]` → `np.float64`），`torch.from_numpy` 拒收标量。
**受影响**：BLCA fold1（305 人 = 38×8 + 1）。已扫全部 25 折，只有这一折 rem=1。
**修复**：`train_pathway_parity.py:749` 改成 `np.asarray(censorship['train'])[indices.numpy()]`。
**未改 batch 划分**（划分决定 epoch 顺序和 optimizer 步数，属于已验证协议）。
**测试**：`test_parity_tail_batch.py`（4 项）。

### 8.2 多癌种清单构建器的三个数据问题

全部在 `scripts/build_parity_manifest.py`：

| 问题 | 症状 | 修复 |
|---|---|---|
| 患者键列名 | 除 BLCA 外全部 `KeyError: 'patient_id'`（有的表用 `case id`，BRCA/LUAD 的 `patient_id` 列全空） | 自动回退到 `case id`，记入 `metadata.patient_key_source` |
| 划分表补齐 | KIRC/HNSC 的 val 列重复填充同一患者（最多 4 次）→ `Each patient must have a unique nonempty ID` | 列内去重保序，记入 `split_padded_duplicate_entries` |
| 特征文件损坏 | HNSC `TCGA-CV-6962` 的 `.pt` 是截断的 zip（缺中央目录），是该患者唯一切片 → HNSC 5 折全挂 | 新增 `--exclude-patients`，记入 `metadata.patients_excluded_by_request` |

**HNSC 排除的说明**：扫描全部 5 折 459 张切片，**只有这 1 个坏文件、这 1 个患者**。
该患者在 fold0-2 属 train、fold3 属 val、fold4 属 train，所以每折各少 1 人。
`EXCLUDE_PATIENTS="hnsc:TCGA-CV-6962"` 按癌种映射（case id 只存在于本癌种表）。

### 8.3 协议标识随队列

`comparison_fold0.py` 的 `PROTOCOL` 原来硬编码 `blca_fold0_...`。
现在从参考跑的 `split` 名推导（如 `5fold/kirc/fold_2` → `kirc_fold2_full_dense_patientwise_v3`），
避免 KIRC 折自我报告成 BLCA、也避免两个癌种被混在一起汇总。
`summary` 仍会拒绝损坏或伪造的标识（用正则校验，不是只比自身一致）。
**BLCA fold0 的标识保持不变**，且其 manifest 与已验证 parity 参考逐字节一致
（`manifest_sha256 = 18d078ae5b829f9bf9ce40a54fea0a80b3ca007b250846178495ba2989367bcd`）。

### 8.4 单臂汇总

`comparison_fold0.py summary` **拒绝单臂**（它要求 5 臂齐全才能互比，
`routed_summary` 里 `sorted(model_id) != sorted(arms)` 会抛错）。
所以写了 `scripts/summarize_multicancer_miib.py` 直接读 miib 的 report。
**没有改动** `comparison_fold0.py` 的汇总逻辑（它是哈希锁定的验证代码）。

---

## 9. 测试与回归状态

- 全仓库 `python -m pytest -q` → **539 passed**（+18 是本批新增）
- 关键不变式：**BLCA fold0 manifest 逐字节未变**（单癌种口径不受影响）
- plan 的 `source_sha256` 与当前源码**完全一致**（已核验 26 个模块）

---

## 10. 给下一个窗口的注意事项

1. **别重启队列**。先 `cat .../logs/queue.log` 看 `[done]` / `[FAIL]`。
2. **别跑其它臂**。用户明确只要 miib。
3. **别用 conda python**（见 §6）。
4. **别动 `comparison_fold0.py` 的核心逻辑**。它的哈希被 plan 锁定，
   改动会让正在跑的折在 `run` 阶段报
   `Input, code or plan changed during run; refuse to publish comparison output`。
5. **参考跑（reference run）不是"另一个臂"**，但每折要跑 30 epoch（约 25 分钟）。
   它是 plan 的硬依赖：提供该折训练折拟合的 bin edges、cohort 输入指纹、模型配置。
   **miib 不使用它的权重**（`stage0_sha256 = None`）。
   已完成的参考跑会被复用（检测条件：report 存在 + checkpoint 存在 + history 恰好 30 epoch）。
6. **plan 每次都重建**（写 `plan.json.new` 再 `mv`），因为 plan 记录源码哈希，
   旧 plan 可能对应旧代码。
7. 报告结论口径：**"miib 在 5 个癌种上的 5 折表现"**，
   不要写成"miib 比其它臂好"（除 BLCA fold0 外未做多臂对照）。
8. 提交信息里要带上 §7 的三条偏差和 §8 的修复，否则后人会误读这批数字。

---

## 11. 提交历史（本批）

```
126d3f9  Run only the MIIB arm for the multi-cancer five folds
f390454  Read the routed arm validation metrics from the correct fields
a08cfd2  Add a read-only monitor for the multi-cancer five-fold queue
8fada44  Fix the parity trainer crash on a single patient tail batch
738a38f  Make the multi-cancer queue script executable
d00fcee  Exclude the HNSC patient whose cached feature file is truncated
ff90599  Prepare the multi-cancer five-fold routed comparison
```

**`126d3f9` 尚未 push 到 origin**。用户此前要求过 push，但本批尚未执行。
