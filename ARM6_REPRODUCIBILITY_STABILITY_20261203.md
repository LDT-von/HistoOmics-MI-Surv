# 第 6 臂复现与运行间稳定性 · 2026-12-03

**问题**：第 6 臂（Fusion CLS 读出）跑一次会不会有变化？换几个种子是否稳定？
**结论**：**不会变化**。严格模式下三次独立进程跑出完全相同的分数，且 checkpoint 与逐患者预测文件逐位一致。

---

## 1. 三次独立进程、三个种子

| 次 | 种子 | 第 35 轮 Harrell C | 验证 NLL |
| --- | --- | --- | --- |
| 1 | 3 | 0.6996830427892234 | 0.8718783855438232 |
| 2 | 13 | 0.6996830427892234 | 0.8718783855438232 |
| 3 | 29 | 0.6996830427892234 | 0.8718783855438232 |

**Harrell C 跨度 = 0.0，NLL 跨度 = 0.0。**

产物逐位一致：

```
arm6 probe checkpoint_last.pt   e9a3cd1da2027aac87bc57a81e23eef8994f5cb1d9252276bbcbb6b948b6526d
arm6 val_predictions_last.csv   ab2853a5bfbf9b440337a0172b48e849688dea467e2b9b8f170d91311379509c
```

三次相同，且与九臂套件 `BLCA_FOLD0_ARMS6_TO_14_35E_20261202_143929` 中臂 6 的第 35 轮逐位一致。

## 2. 同种子重复跑，以及两种确定性模式的对照

三次重复全部把种子固定为 3（排除种子效应），分别用严格模式与宽松模式各跑三次：

| 模式 | 三次第 35 轮 C | C 跨度 |
| --- | --- | --- |
| 严格（`warn_only=False`） | 0.6996830427892234 × 3 | **0.0** |
| 宽松（`warn_only=True`，归档口径） | 0.6996830427892234 × 3 | **0.0** |

## 3. 为什么宽松模式也没有波动

**第 6 臂的读出阶段根本不产生注意力反向。**

```194:194:/data1/arms6-14-release/comparison_miib_readout.py
        model.eval().requires_grad_(False)
```

编码器全程冻结且处于 `no_grad` 下，只有线性探针有梯度：

```127:129:/data1/arms6-14-release/comparison_miib_readout.py
    probe = nn.Linear(train_features.shape[1], settings['n_bins']).to(device)
    nn.init.zeros_(probe.weight)
    nn.init.zeros_(probe.bias)
```

因此**不存在 Flash Attention 反向 kernel**，`warn_only` 允许的那个非确定归约在这条路径上从未被调用。两种模式因此得到同一结果。

## 4. 这修正了什么

`MIIB_ATTENTION_NONDETERMINISM_20261201.md` 记录的运行间波动（两次 0.702060 / 0.641046，跨度 0.061；五次取值跨度 0.119）来自 **`miib_full_query` 训练臂的 SSL 前向与反向**，**不是**读出臂。读出臂不训练注意力，所以它一直是确定的。

## 5. 换种子为什么无效（不是稳定性证据）

第 6 臂没有可被种子影响的随机源：

- 探针**零初始化**（`nn.init.zeros_`），起点与种子无关
- 优化器是普通 `AdamW`，无随机性来源
- 患者批次来自固定的 `torch.Generator`，与全局种子无关
- 编码器用的是**归档训练好的权重**，`load_state_dict` 覆盖了初始化，所以 `--init-seed` 同样不改变它

因此三次换种子得到相同结果是**必然的**，它证明的是"同轨迹可复现"，**不是**"对初始化不敏感"。要测初始化敏感性需要重训 SSL 阶段并改变 `--init-seed`，那是第 5 臂重训的工作，不是读出臂的工作。

## 6. 这证明了什么，没证明什么

**证明了**
- 第 6 臂的读出流程是确定性的，0.699683 是一个可以引用和比较的数
- 同口径同轨迹可以逐位复现，这让九臂之间的横向比较在读出臂上不受运行噪声干扰

**没有证明**
- **方法有效性**：0.6997 是 77 名开发验证患者上的 C-index，外测从未加载（`test_evaluated: false`）
- **优于别的方法**：第 6 臂是归档第 5 臂 `miib_full_query` 的复现，其前 30 轮与归档逐位相同
- **九臂之间的差是真实差异**：臂 6（0.6997）与臂 14（0.6735）相差 0.026，但这是 77 人开发集上的单折读数，C-index 分辨力为 1/1261 = 0.000793，且这批患者反复参与选轮

本记录只回答"第 6 臂跑一次会不会变"：**不会**。

---

## 产物

| 文件 | 内容 |
| --- | --- |
| `results/blca_fold0_arm6_stability_20261203/stability_seeds_3_13_29.json` | 三种子三次复现，跨度 0.0 |
| `results/blca_fold0_arm6_stability_20261203/stability_by_mode.json` | 严格 / 宽松模式各三次，跨度均为 0.0 |

运行目录：
`/data1/decur_runs/ARM6_STABILITY_20261203_005019`（三种子）
`/data1/decur_runs/ARM6_SPREAD_MODES_20261203_010148`（两种模式）

## 复现

```bash
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd /data1/arms6-14-release
/data1/venv_cu128/bin/python -u scripts/repeat_arm6_stability.py \
  --out <新目录> --device cuda:0 --repeats 3 --seeds 3,13,29
/data1/venv_cu128/bin/python -u scripts/measure_arm6_spread_by_mode.py \
  --out <新目录> --device cuda:0 --repeats 3
```
