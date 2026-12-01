# 交接简报 · 多癌种 5 折 × MIIB Full-Query（可直接粘贴给另一个窗口）

> 完整细节见仓库内 `MULTICANCER_MIIB_HANDOFF_20261201.md`。
> 仓库 `/data1/MDeCUR-Surv-ldt`，HEAD `93c7dc6`（**未 push**）。

---

## 任务

**只跑 `miib_full_query` 一个臂**，5 癌种 × 5 折 = 25 折。
**不要跑** `routed_ru_nll` / `routed_ru_aux` / `routed_s_nll` / `routed_s_miib` / `stage0`。

选它的依据：BLCA fold0 的 5 臂对照在 prespecified 第 30 轮，
`miib_full_query` 排第 1（Harrell_C 0.702060，NLL 0.886196），
第 2 是 `routed_ru_aux` 0.671157，第 5 是 `routed_ru_nll` 0.577655。
归档文件 `results/routed_five_arm_curves_fold0_20261130.json`。

这个臂**完全独立**：从随机权重开始 → 30 epoch 自监督预训练 → 冻结融合编码器 →
30 epoch 线性生存探针。**不消费** stage0 或任何 routed 臂的产物
（`report.json` 里 `stage0_sha256 = None`）。

---

## 现在跑到哪了

**队列正在运行**（不要重启，除非它真的死了）：

```
[done]  blca fold0  2026-12-01T09:21:43
[done]  blca fold1  2026-12-01T09:21:46
[done]  blca fold2  2026-12-01T10:29:20
[done]  blca fold3  2026-12-01T10:29:23
[done]  blca fold4  2026-12-01T11:39:36
[done]  kirc fold0  2026-12-01T11:37:17
[start] kirc fold1 / kirc fold2
```

**BLCA 5 折已全部完成**（`miib_full_query` 第 30 轮）：

| 折 | Harrell_C | NLL |
|---|---|---|
| fold0 | 0.6593 | 0.9124 |
| fold1 | 0.6971 | 0.8995 |
| fold2 | 0.6205 | 0.8688 |
| fold3 | 0.6066 | 0.7305 |
| fold4 | 0.6557 | 0.8664 |
| **mean ± sd** | **0.6478 ± 0.0356** | **0.8555 ± 0.0726** |

KIRC fold0 已完成：**C = 0.7725**，NLL = 0.6155。

**耗时实测**：参考跑 25 分钟/折 + miib 臂 36 分钟/折 = **~61 分钟/折**
（GPU 上有其它进程并发时 miib 涨到 45 分钟）。
25 折 ÷ 2 并行 ≈ **13 小时**。预计 **12-01 晚间**全部跑完。

---

## 关键命令

```bash
PY=/data1/venv_cu128/bin/python

# 监控（只读，安全）
$PY /data1/MDeCUR-Surv-ldt/scripts/monitor_multicancer_fivefold.py

# 队列日志
cat /data1/decur_runs/MULTICANCER_5FOLD_RUNS/logs/queue.log

# 单折 miib 逐轮日志
grep '"stage"' /data1/decur_runs/MULTICANCER_5FOLD_RUNS/blca_fold0/miib_full_query.log | tail -5

# 汇总（跑完后）
$PY /data1/MDeCUR-Surv-ldt/scripts/summarize_multicancer_miib.py \
  --root /data1/decur_runs/MULTICANCER_5FOLD_RUNS \
  --out results/multicancer_miib_summary_20261201.csv
```

**续跑**（已有 `summary.json` 的折自动跳过）：

```bash
cd /data1/MDeCUR-Surv-ldt
nohup bash scripts/run_multicancer_fivefold_queue.sh --workers 2 \
  > /data1/decur_runs/MULTICANCER_5FOLD_QUEUE.log 2>&1 &
```

**miib 日志的三种行**，只有第三行是成绩：

```json
{"stage": "miib_ssl", "epoch": 13, "batches": 14, "loss": -1.638}
{"stage": "miib_probe", "epoch": 30, "batches": 14, "nll": 0.747}
{"stage": "supervised_validation", "model": "miib_full_query", "epoch": 30, "Harrell_C": 0.659, "NLL": 0.912}
```

---

## 环境（用错会直接失败）

- 解释器 **`/data1/venv_cu128/bin/python`**（torch 2.8.0+cu128，唯一支持 RTX 5090 / sm_120）
- ⚠️ **不要用 conda 的 python**（torch 2.6.0+cu124 只到 sm_90，在 5090 上报
  `no kernel image is available for execution on the device`）
- 单卡 RTX 5090 33.7 GB，`cuda:0`，2 进程共享
- `PYTHONHASHSEED=0`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`（脚本内已设）

---

## 数据位置

| 用途 | 路径 |
|---|---|
| 25 折输入清单（已建好，预检 25/25 通过） | `/data1/decur_runs/MULTICANCER_5FOLD_INPUTS/<cancer>_fold<N>/` |
| 运行根目录 | `/data1/decur_runs/MULTICANCER_5FOLD_RUNS/<cancer>_fold<N>/` |
| 队列日志 | `/data1/decur_runs/MULTICANCER_5FOLD_RUNS/logs/queue.log` |
| patch 特征 | `/data/CPathPatchFeature/<cancer>/uni/pt_files` |
| RNA 矩阵 | `/data1/dataset_csv/raw_rna_data_inter/<cancer>_rna_inter.csv` |
| 临床 / 划分 | `/data1/dataset_csv/clinical/all/` / `/data1/dataset_csv/splits/5fold/` |

癌种与规模：

| 癌种 | 唯一患者 | 事件 | train/val |
|---|---|---|---|
| blca | 380 | 128 | 303-305 / 75-77 |
| kirc | 488 | 114 | 390-391 / 97-98 |
| luad | 457 | 132 | 365-366 / 91-92 |
| hnsc | 436 | 140 | 348-350 / 86-88 |
| skcm | 388 | 165 | 310-311 / 77-78 |

---

## 四条必须写进报告的偏差

1. **同一份代码 + 同一份输入 + 同一个 plan，会产出不同的分数（最重要）**
   **决定性实验**：用旧提交 `f2e3978` 的 worktree + **旧代码**重建 plan，
   得到 `c9fa46d586a0d9e4111072935db75f4ab079e509fe938d80fbef2e298f71fba9`，
   **与旧归档 plan 逐位一致**（`sha256sum` 双侧核对），再用这份代码重跑同一个 miib 臂：

   | 运行 | 代码 | plan | **Harrell_C (ep30)** |
   |---|---|---|---|
   | 旧归档 11-30 | 旧 | `c9fa46d5…` ✅ | **0.702060** |
   | **复现 12-01** | **旧（同一份）** | `c9fa46d5…` ✅ | **0.589540** |
   | 新队列 12-01 | 新 | `7e0dbabd…` | **0.659271** |

   **同一份代码跑出 0.702060 与 0.589540，差 0.113——比新旧代码之间的差距（0.043）还大。**

   逐项排除（全部实测）：35 个模块源码哈希（34 个完全一致，唯一不同的
   `comparison_fold0` **只改 protocol 推导与汇总，无训练逻辑改动**）、
   manifest / survival_reference / 380 个 RNA npy（**逐字节一致**）、
   bin_edges / path_dim / rna_dim / settings / miib_settings（**全部一致**）、
   患者划分 / 事件数 / 抽样哈希 / 调度哈希（**全部一致**）、
   权重初始化（两个独立进程 **逐位相同**）、
   SSL 单步（同进程 / 跨进程 / 4 进程并发 **逐位相同**，极差 0.000e+00）、
   miib 是否依赖其它臂（**不依赖**，`stage0_sha256 = None`）。

   **所以差异不是代码、不是数据、不是 plan、不是种子、不是单步算子的非确定性、
   也不是臂间依赖。**
   观察到：机器在 **2026-12-01 02:32 重启过**，旧归档跑在 11-30 20:19（重启前）。
   同一天两条 SSL 曲线平均差 7.8e-3，跨重启那条平均差 3.6e-2（4.6 倍）。
   ⚠️ 但 **SSL loss 差异极小（ep30 差 7e-3），最终 C 却差 0.113** ——
   探针阶段对极小的特征差异高度敏感，**SSL loss 收敛值不能用来判断两次运行是否等价**。

   → **单折完全不可复现（波动达 0.11）；任何结论必须看多折均值 + sd；
   差距 < 0.10 的臂间比较在单折甚至 5 折上都无法判定。**
   → ⚠️ **旧归档「miib 排第 1，C=0.7021」这个排名建立在一次特定运行上**，
   它与第 2 名 `routed_ru_aux`（0.6711）的差距**小于运行间波动，不构成有效证据**。

   ⚠️ **不要用"Flash Attention 非确定性"解释这个差异**——该说法已被实测推翻。
   ⚠️ **不要用"新旧代码不同"解释**——旧代码重建的 plan 与旧归档逐位一致。
   ⚠️ **不要用"miib 依赖其它臂"解释**——`stage0_sha256 = None`，miib 完全独立。

2. **RNA 输入侧转导泄漏**
   上游 z-score 在**全队列矩阵**上拟合（含验证折）。实测：全矩阵均值≈0 的基因
   6134/17025，仅用 train(303) 拟合则是 **0/17025**。处理顺序是"先按观测子集
   z-score、后常数插补"（2845 个基因截断型，16.7%，平均每行 28.5% 的列填常数）。
   `rna_scale_policy='none'` 使其原样进模型。
   → 输入侧泄漏非标签泄漏；5 臂共用同输入不影响排序；
   **不要跨癌种比绝对 C 值**，只做癌种内比较。

3. **KIRC / HNSC / SKCM patch 预算只够一半**
   每张切片固定 2048 个 patch，协议预算 4096，`select_patch_rows` 取
   `min(4096, total)`=2048，**不足零填充**。BLCA / LUAD 是全量（6493-29195）。

4. **单视图，不是双视图**
   `--path-views single_view`，每张切片一行 patch 特征配一个 bag，强制关闭所有
   辅助项，`encoder_status='unverified'`。本机**没有任何原始 WSI**（.svs/.ndpi）。
   BLCA 另有 `chief`(768) / `gigap`(1536) / `r50`(1024)，**其它四癌种没有**。

---

## 本批修过的真实缺陷（已提交，勿回退）

| 缺陷 | 根因 | 修复 |
|---|---|---|
| `TypeError: expected np.ndarray (got numpy.float64)` | 训练人数 mod batch_size=1 时尾批 1 人；**用 torch 张量索引 numpy 数组会退化成标量** | `train_pathway_parity.py:749` 改用 `np.asarray(...)[indices.numpy()]`；**未改 batch 划分**（划分属已验证协议） |
| 多癌种清单 `KeyError: 'patient_id'` | 除 BLCA 外用 `case id`，BRCA/LUAD 的 `patient_id` 全空 | 自动回退 `case id`，记入 `metadata.patient_key_source` |
| `Each patient must have a unique nonempty ID` | KIRC/HNSC 的 val 列重复填充同一患者 | 列内去重保序，记入 `split_padded_duplicate_entries` |
| HNSC 5 折全挂 | `TCGA-CV-6962` 的 `.pt` 是**截断的 zip**（缺中央目录），且是其唯一切片 | 新增 `--exclude-patients`，记入 `metadata.patients_excluded_by_request` |

HNSC 排除说明：扫全部 5 折 459 张切片，**只有这 1 个坏文件、1 个患者**。
它在 fold0-2 属 train、fold3 属 val、fold4 属 train，所以每折各少 1 人。
`EXCLUDE_PATIENTS="hnsc:TCGA-CV-6962"` 按癌种映射。

**protocol 标识**：原来硬编码 `blca_fold0_...`，现从参考跑的 split 名推导
（如 `5fold/kirc/fold_2` → `kirc_fold2_full_dense_patientwise_v3`），避免 KIRC 折
自我报告成 BLCA。BLCA fold0 标识不变，其 manifest 仍逐字节等于已验证参考
（`18d078ae5b829f9bf9ce40a54fea0a80b3ca007b250846178495ba2989367bcd`）。

**单臂汇总**：`comparison_fold0.py summary` **拒绝单臂**（要求 5 臂齐全才能互比），
所以另写了 `scripts/summarize_multicancer_miib.py` 直接读 miib report。
**没有改动** `comparison_fold0.py` 的汇总逻辑（它是哈希锁定的验证代码）。

---

## 给下一个窗口的硬性提醒

1. **别重启队列**。先 `cat .../logs/queue.log` 看 `[done]` / `[FAIL]`。
2. **别跑其它臂**。用户明确只要 miib。
3. **别用 conda python**。
4. **别动 `comparison_fold0.py` 的核心逻辑**——它的哈希被 plan 锁定，改动会让
   正在跑的折报 `Input, code or plan changed during run; refuse to publish
   comparison output`。
5. **参考跑不是"另一个臂"**，但每折要 30 epoch（25 分钟）。它是 plan 的硬依赖：
   提供该折训练折拟合的 bin edges、cohort 输入指纹、模型配置。
   **miib 不使用它的权重**。已完成的参考跑会被复用（判据：report 存在 +
   checkpoint 存在 + history 恰好 30 epoch）。
6. **plan 每次重建**（写 `plan.json.new` 再 `mv`），因为 plan 记录源码哈希。
7. **结论口径**：「miib 在 5 个癌种上的 5 折表现」。
   **不要写成**「miib 比其它臂好」——除 BLCA fold0 外没做多臂对照。
8. **提交信息要带上 §偏差 的四条和 §缺陷 的四行**，否则后人会误读这批数字。
9. `93c7dc6` **尚未 push**。

---

## 测试状态

- 全仓库 `python -m pytest -q` → **539 passed**（本批 +18）
- plan 的 `source_sha256` 与当前源码**完全一致**（26 个模块逐个核对）
