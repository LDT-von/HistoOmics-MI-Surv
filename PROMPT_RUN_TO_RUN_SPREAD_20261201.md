# 提示词 · 说明「同一份代码跑出不同分数」这个问题

> 可直接粘贴给另一个窗口 / 另一个会话 / 未来的自己。
> 仓库：`/data1/MDeCUR-Surv-ldt`，分支 `main`，HEAD `ada61c38`（已推送）。

---

## 提示词 A —— 让另一个窗口接手排查

```
仓库 /data1/MDeCUR-Surv-ldt，分支 main，HEAD ada61c38（已推送，git pull 即可）。

【任务】多癌种 5 折 × miib_full_query 单臂运行。目前 BLCA 5 折 + KIRC 4 折已完成，
产物在 /data1/decur_runs/MULTICANCER_5FOLD_RUNS/。请先读
MULTICANCER_MIIB_HANDOFF_20261201.md 和 MULTICANCER_MIIB_BRIEF_20261201.md。

【已发现的问题，请先看这个】
BLCA fold0 的 miib_full_query 臂，Harrell_C 在三次运行里给出三个不同值：

  旧归档 2026-11-30（代码 A）  C = 0.702060   plan c9fa46d5…
  复现 2026-12-01（代码 A，同一份）C = 0.589540   plan c9fa46d5…（与旧归档逐位一致）
  队列   2026-12-01（代码 B）  C = 0.659271   plan 7e0dbabd…

即：同一份代码、同一个 plan（sha256 逐位相同）、同一份数据，差 0.113。
这比新旧代码之间的差距（0.043）还大，所以「分数不同」不是代码改动造成的。

【已逐项排除的原因，全部实测过】
- 35 个哈希模块：34 个逐位一致；唯一不同的 comparison_fold0 只改 protocol 推导
  与汇总逻辑，无任何训练路径改动
- manifest / survival_reference.csv / 380 个 RNA npy：逐字节一致
- bin_edges / path_dim / rna_dim / settings / miib_settings：全部一致
- 患者划分 / 事件数 / training_sampling_sha256 / training_schedule_sha256：全部一致
- 权重初始化（两个独立进程）：逐位相同
- SSL 单步（同进程 / 跨进程 / 4 进程并发）：逐位相同，极差 0.000e+00
- miib 不依赖其它臂：stage0_sha256 = None（4 个 routed 臂才有 f8fc12fc…）

【尚未排除的变量，请重点查】
1. 复现实验当时与队列并发（GPU 95% 占用），旧归档是独占跑的。
   合成张量在并发下逐位相同，但真实负载（4096 patch）是另一回事。
   → 需要一次 GPU 独占的干净重跑做对照。
2. 机器在 2026-12-01 02:32 重启过，旧归档跑在 11-30 20:19（重启前）。
   跨重启的那条 SSL 曲线平均差 3.6e-2，同一天两条平均差 7.8e-3（4.6 倍）。
3. 探针阶段对极小特征差异高度敏感：SSL ep30 三次只差 7e-3，C 却差 0.113。
   所以不能用 SSL loss 收敛值判断两次运行是否等价。

【已知方法论陷阱】
写报告时不要用这三种解释，都已被实测推翻：
  ① "Flash Attention 非确定性"  ② "新旧代码不同"  ③ "miib 依赖其它臂"

【已知结论，写报告必须交代】
单折数字不可复现，波动达 0.11。旧归档「miib 排第 1，C=0.7021」建立在一次特定
运行上，它与第 2 名 routed_ru_aux（0.6711）的差距小于运行间波动，不构成有效证据。
任何结论必须基于多折均值 + sd。

【不要做的事】
- 不要重启队列，除非确认它真的死了（已完成折会跳过）
- 不要跑其它臂，用户只要 miib_full_query
- 不要用 conda 的 python（torch 2.6 只到 sm_90，5090 会报 no kernel image）
- 不要动 comparison_fold0.py 的核心逻辑（plan 按源码哈希锁定）
- 不要改动已推送的协议常量

【环境】
解释器 /data1/venv_cu128/bin/python（torch 2.8.0+cu128，唯一支持 RTX 5090/sm_120）
GPU 单卡 RTX 5090 33.7GB，cuda:0，PYTHONHASHSEED=0，CUBLAS_WORKSPACE_CONFIG=:4096:8

【参考】
复现实验证据 results/run_to_run_spread_20261201.json
回归守卫 test_run_to_run_spread.py（6 项）
```

---

## 提示词 B —— 让另一个窗口跑「GPU 独占的干净重跑」

```
仓库 /data1/MDeCUR-Surv-ldt，main 分支，HEAD ada61c38。

请做一次 GPU 独占的对照实验，用来判定「同一份代码跑出不同分数」的根因。

【背景】
BLCA fold0 的 miib_full_query 臂：
  旧归档 11-30（独占跑）C = 0.702060
  复现   12-01（与队列并发跑）C = 0.589540
  队列   12-01（新代码，并发跑）C = 0.659271
代码、plan（sha256 逐位一致）、数据、患者划分、种子全部相同。

【要验证的假设】
复现实验当时与队列并发（GPU 95% 占用），旧归档是独占跑的。
如果并发负载是根因，那么 GPU 独占重跑应当复现出接近 0.702 的结果。

【实验要求】
1. 确认 GPU 独占：nvidia-smi --query-compute-apps=pid,used_memory 应为空。
   有其它进程就先等，不要杀别人的任务。
2. 用旧提交 f2e3978 的 worktree（+ 旧代码）重建 plan，
   校验 sha256 == c9fa46d586a0d9e4111072935db75f4ab079e509fe938d80fbef2e298f71fba9
   与旧归档逐位一致后再开跑。
3. 只跑 --model miib_full_query，BLCA fold0，30 SSL + 30 探针 epoch。
4. 记录：SSL ep1/ep30 的 loss、探针末轮 Harrell_C 与 NLL、墙钟时间、
   以及开跑前后的 nvidia-smi 占用。
5. 输出目录放在 /data1/decur_runs/ 下的新名字，不要覆盖已有产物。

【判定标准】
  若末轮 C ≈ 0.70  → 根因是并发负载，报告中写「并发状态影响数值，单折不可复现」
  若末轮 C ≈ 0.59  → 并发不是根因，需要继续查（重启前后的 GPU 状态差异等）
  若末轮 C ≈ 0.66  → 说明还有第三个变量

【不要做的事】
- 不要跑完整 25 折队列
- 不要改动 comparison_fold0.py / comparison_miib.py（plan 按源码哈希锁定）
- 不要动已推送的协议常量
```

---

## 提示词 C —— 写报告时如何表述

```
写这一段时请严格按下面的口径，不要自由发挥。

【错误表述（禁止）】
- "miib 臂在 BLCA fold0 达到 Harrell C 0.7021，优于其它臂"
- "由于 Flash Attention 非确定性，单折数值会有波动"
- "新代码比旧代码性能下降"

【正确表述】
在 BLCA 五折上，miib_full_query 的验证 Harrell C 为 0.6478 ± 0.0356
（逐折 0.6593 / 0.6971 / 0.6205 / 0.6066 / 0.6557），NLL 为 0.8555 ± 0.0726。

本批的核心发现是：单折数值在同一份代码、同一个 plan（sha256 逐位一致）、
同一份数据下不可复现。同一臂在 BLCA fold0 的三次运行分别给出
0.702060 / 0.589540 / 0.659271，跨度 0.113。已逐项排除代码、数据、plan、
随机种子、患者划分与臂间依赖，差异来源尚未定位到单一因素。

因此本批报告以多折均值与标准差为准，不以单折数字作结论。

由此，旧归档五臂对照中「miib 排第 1」的排名不构成有效证据：它与第 2 名
routed_ru_aux（0.6711）的差距 0.031 小于观测到的运行间波动 0.113。
本批是跨癌种泛化性检验，不是臂间比较。

另需交代四条已知偏差：RNA 输入侧转导泄漏（z-score 在全队列矩阵上拟合，
含验证折样本）；KIRC/HNSC/SKCM 每张切片仅 2048 patch、协议预算 4096，
不足部分零填充；使用 single_view 特征，非双视图，encoder_status=unverified；
本机无原始 WSI。
```

---

## 提示词 D —— 恢复队列（如果远端那台要续跑）

```
仓库 /data1/MDeCUR-Surv-ldt，main 分支，HEAD ada61c38。

请恢复多癌种 5 折 × miib_full_query 单臂队列。
先读 MULTICANCER_MIIB_HANDOFF_20261201.md。

队列脚本会跳过已有 summary.json 的折，所以直接续跑即可：

  cd /data1/MDeCUR-Surv-ldt
  nohup bash scripts/run_multicancer_fivefold_queue.sh --workers 2 \
    > /data1/decur_runs/MULTICANCER_5FOLD_QUEUE.log 2>&1 &

监控（只读，安全）：
  /data1/venv_cu128/bin/python scripts/monitor_multicancer_fivefold.py
  cat /data1/decur_runs/MULTICANCER_5FOLD_RUNS/logs/queue.log

汇总：
  /data1/venv_cu128/bin/python scripts/summarize_multicancer_miib.py \
    --root /data1/decur_runs/MULTICANCER_5FOLD_RUNS \
    --out results/multicancer_miib_summary_<日期>.csv

硬性提醒：
- 只跑 miib_full_query，不要跑其它臂
- 解释器必须用 /data1/venv_cu128/bin/python
- 不要改 comparison_fold0.py 的核心逻辑（plan 按源码哈希锁定，会导致运行中途报错）
- 完成后在报告里给出每个癌种的均值与 sd，并按「提示词 C」的口径表述
```
