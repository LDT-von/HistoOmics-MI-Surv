# 第 6 臂 · 多癌五折从头重跑（2026-12-03）

## 为什么重跑

上一批的第 6 臂结果（BLCA fold0 的 0.699683）**不是从头训练的**：

- 那一批的 6–9 臂是**读出**臂，读取归档 `ROUTED_FIVE_ARM_CURVES_FOLD0_20261130_154931_rtvT11` 里已存在的 MIIB 权重，只训练生存读出头。
- 归档权重是用 **legacy 注意力**（`nn.MultiheadAttention` + BF16 autocast）训练的。legacy 在这张 5090 上会派发到 **Flash Attention**，其 backward 沿序列并行归约 dq/dk/dv，**归约顺序跟随线程调度**，因此同一份代码两次运行可以给出不同分数。
- 实测这个不确定性很大：`test_run_to_run_spread.py` 记录了同代码两次运行 Harrell C 相差 **0.113**（0.702060 对 0.589540），比归档与当前实现之间的差（0.043）还大。

多癌队列沿用了同一套宽松设置，所以旧产物的每一折都带着这个不确定性，**五折均值不可信**。

本批因此从头重跑：**每个（癌症，折）都从随机初始化开始，SSL 预训练编码器，再训练读出头**，全程严格确定性。

## 口径

| | 本批 | 归档 / 上一批 |
|---|---|---|
| 注意力 | `ExplicitMultiheadAttention`，float32，显式 matmul | `nn.MultiheadAttention`，BF16 autocast，Flash dispatch |
| 确定性 | `torch.use_deterministic_algorithms(True)`，TF32 关闭 | 宽松（`warn_only`） |
| SSL 轮数 | 30 | 30 |
| 读出轮数 | 35 | 30（归档）/ 35（上一批读出） |
| 初始化 | 随机（seed 3），每折独立 | 归档权重 |

`ExplicitMultiheadAttention` 与 `nn.MultiheadAttention` 的**参数集和初始化完全一致**，state dict 可双向加载；只有前向计算不同（只算 CLS 行，float32）。`fe30f5b` 的实测：在 17/129/1024 token 上 CLS 行与参考实现相差 6e-08，即 float32 舍入水平；在真实的 4097 token 形状上 backward 逐位可复现。

**代价**：本批的数字不能与归档的 0.702060 或上一批的 0.699683 并列比较。这是必须付的代价——旧数字是一次抽样，不是可复现的量。

## 已删除的产物

| 目录 | 大小 | 理由 |
|---|---|---|
| `/data1/decur_runs/MULTICANCER_5FOLD_RUNS/` | 3.2 G | 11 折的旧多癌产物（宽松模式） |
| `/data1/decur_runs/BLCA_FOLD0_ARMS6_TO_14_35E_20261202_143929/` | 194 M | 上一批 6–14 臂（读出，非从头） |
| `/data1/decur_runs/ARM6_STABILITY_20261203_00*` | 小 | 第 6 臂读出稳定性测量 |
| `/data1/decur_runs/ARM6_SPREAD_MODES_20261203_010148/` | 1.3 M | 两种注意力模式的对照 |

删除前的凭证已归档到 `results/deleted_20261203_evidence/`（96 KB）：
- `arm6_stability_by_mode.json` —— strict/permissive 对照
- `arm6_stability_three_seeds.json` —— 三种子读出
- `old_summary.csv` / `old_summary_curves.csv` / `old_fold_summaries/` —— 旧多癌分数
- `arms6_to_14/` —— 上一批 6–14 臂的曲线 CSV 与图

## 代码改动

`comparison_fold0.py` 三处，`scripts/` 三处：

1. **`make_plan` 新增 `epochs` 参数。** 监督轮数预算原先写死在 `SETTINGS['epochs'] = 30`，而本批协议要 35 轮。预算现在是 plan 的属性——runner 拒绝覆盖它，所以预算必须随 plan 走。plan 校验时重建 plan 并逐字节比对，预算因此被锁定。
2. **`summarize` 的 routed 分支从报告里读回预算**，不再假定 30。所有报告必须报同一个预算，否则不是同一折。
3. **`scripts/run_multicancer_fivefold_miib.sh`** 增加 `--epochs 35`（默认）、`EPOCHS` 环境变量、`SKIP_REFERENCE` 开关；文档说明"从头"的含义。
4. **`scripts/summarize_multicancer_miib.py`** 的 selection 文字改为从数据读取实际轮数。
5. **`scripts/monitor_multicancer_fivefold.py`** 的 SSL/探针轮数从该折的 plan 读取，不再硬编码 30。

新增回归测试 `test_the_epoch_budget_travels_with_the_plan`（`test_comparison_fold0.py`）：锁住预算随 plan 走、自监督预算不受影响、非法预算被拒、以及 plan 重建往返一致。

## 运行

```bash
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd /data1/MDeCUR-Surv-ldt
bash scripts/run_multicancer_fivefold_queue.sh --workers 1
```

- 串行 1 worker：单个 reference 训练进程占约 28 GB 内存（本机 62 GB），并发 2 有 OOM 风险。
- 队列可恢复：已完成的折（存在 `summary.json`）会被跳过，中断后重跑同一条命令即可。
- 进度监控：`/data1/venv_cu128/bin/python scripts/monitor_multicancer_fivefold.py`

### 每折的两个阶段

1. **reference**（30 轮 stage-0 parity 训练，约 24 分钟）—— **不是第 6 臂的产物**。它存在只是因为 plan 需要它的模型配置、训练集拟合的分箱边界和队列输入指纹。`load_inputs` 会核对它必须是完成的 30 轮 seed3 DSS parity aux-off 运行。上一批的 reference 是 2026-12-01 生成的，而 `train_pathway_parity.py` 在同日改过（`778ffd0` 修尾批崩溃），因此旧 reference 与当前代码对不上，必须重训。
2. **第 6 臂**（SSL 30 轮 + 探针 35 轮，约 12.5 分钟）—— 报告里 `stage0_sha256` 为 `None`，证明它不消费任何其他臂的检查点。

### 时间

25 折 × (24 + 12.5) 分钟 ≈ **15 小时**。

## 已完成的验证

- 25 个输入队列全部加载正常（2026-12-03，`scripts/check_multicancer_fivefold_inputs.py`）：BLCA 303+77、KIRC 390+98、LUAD 366+91、HNSC 348+88、SKCM 310+78，每折两个划分都有事件。
- 全仓库回归：**561 passed**（改动前）、新增测试后仍全过。
- BLCA fold0 端到端跑通：SSL 30 轮 + 探针 35 轮，`deterministic_algorithms: strict`，TF32 关闭，末轮 Harrell C = **0.651347**，NLL = 0.894632，`optimizer_steps` = 490。
- SSL 第 1 轮的损失（`-1.0216004949505046`）与独立进程的烟测逐位相同，说明同种子下训练路径可复现。

## 限制

- **每折都是开发验证集上的分数**，不是独立测试集。队列从未读取 outer test。
- **RNA 矩阵在上游对整张队列矩阵做了 z-score**，验证折参与了输入统计。这是输入侧转导泄漏，**所有臂共享**，不影响同一癌症内的排名（`RNA_MATRIX_PROVENANCE_AUDIT_20261117.md`）。
- **病理输入是缓存 UNI v1 特征的单视图**，不是两种图像变换的双视图。
- **KIRC、HNSC、SKCM 每张切片恰好缓存 2048 个 patch**，协议预算是 4096，缺口用零填充。
- **只跑了第 6 臂。** 与其余四臂的排名仍取自经过验证的 BLCA fold0 对照，对其他队列不成立。
- 五折均值是**折级平均**（每折等权），不合并患者，所以验证队列大的折不会获得更多权重。
