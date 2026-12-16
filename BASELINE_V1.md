# HistoOmics-MI-Surv v1.0.0

方法简称 **HistoOmics-MI-Surv v1**。实验标识 **BLCA_5Fold_Shared4096_B16_E100_ValPeak5**。Git 标签 `histoomics-mi-surv-v1.0.0`。训练源码提交 `670558b7d59d2b45efa55e727fae55371e31a93a`。标签还包含开发说明与副本工具，模型和训练包与此提交一致。

本机基线仓库在 `E:\HistoOmics-MI-Surv\explorations\server_blca_fusion_four_delivery`。本文件中的相对路径均以此仓库为起点。禁止在基线目录直接改模型、重写标签或覆盖已有结果。

## 给接手开发的 AI

1. 在上述仓库运行 `python -X utf8 -B new_variant.py rna-adapter`。替换末尾示例为本次模块短名。工具核验基线源码和训练包，在工作区 `variants` 下创建独立 Git 仓库、分支、包名和实验输出名。不会复制原仓库未跟踪的脚本。若名称已存在，先核对该副本的 VARIANT.md。
2. 进入打印出的新目录，读取 VARIANT.md，确认 Git 根目录和分支。只在副本添加模块。结构查询指定新目录的 CodeGraph 项目，避免修改同名旧文件。每次实验记录相对 v1 的变化。不得把新模块写回基线或直接复用旧训练包启动。
3. 尽量保持其他因素固定。更新合成测试、打包并验证新包，确认其 NAME、日志、输出目录和 SHA256。新版本独立撰写启动说明。旧 SHARED4096_SERVER.md 中的包和哈希仅适用于 v1。未经用户要求不启动真实训练、不发布。

## 代码定位

| 要修改的部分 | 从这里读起 |
|---|---|
| 唯一运行入口、配置、五折和输出 | [scripts/shared4096.py](scripts/shared4096.py) 中的 CONFIG、main、queue、run_fold |
| 抽样、双视图、训练 | 同文件 indices、SharedTraining.sample、SharedTraining.batch、train |
| 模态适配、融合和协同编码器 | 同文件 SharedMIIB、initialize，及 [comparison_miib.py](comparison_miib.py) 的 FullQueryMIIB、ssl_view、four_cls。训练和冻结推理都要走新增模块，score_snapshots 要能重建相同模型 |
| 自监督目标 | [comparison_miib.py](comparison_miib.py) 的 miib_loss；[scripts/noon234.py](scripts/noon234.py) 的 paired_loss 和 geometry；[scripts/offdiag234.py](scripts/offdiag234.py) 的 relation。实际加权在 SharedTraining.batch |
| 生存头 | [scripts/offdiag234.py](scripts/offdiag234.py) 的 fit_new 调用 [scripts/rank234.py](scripts/rank234.py) 的 choose、design、solve、logits |
| 模型选择与报告 | scripts/shared4096.py 的 score_snapshots、fit_and_score、peak_row、summary、check_report |
| 打包和验证 | [build_shared4096.py](build_shared4096.py)、[test_shared4096.py](test_shared4096.py)、[SHARED4096_SERVER.md](SHARED4096_SERVER.md) |

## 固定协议

BLCA / UNI / DSS，原 0–4 折，seed 13，顺序种子 3。每折从头训练 100 轮。每轮按患者从全部切片均匀无放回抽一次最多 4096 行，短袋全保留。两视图共享行号与顺序，分别对 UNI 和标准化 RNA 独立加高斯噪声，标准差 0.20。每轮 19 批，前 18 批每批 16 人，末批 15、16 或 17 人。GPU 池化分组 4 人，损失按整批计算。

第一阶段为 MIIB + 原始几何约束 + 0.25 × offdiag。每 5 轮保存一次编码器。第二阶段依次冻结 20 个快照，在训练折内交叉验证选参并拟合单个 Four CLS 头。每折取 val C-index 最高点，同分取最早轮，NLL 取同轮。五折等权平均，另报固定第 100 轮结果。验证峰值有选轮偏差，不作独立测试成绩。禁止访问外测。

## 版本与证据

- 训练包 `BLCA_5Fold_Shared4096_B16_E100_ValPeak5.pyz`，SHA256 为 `170aee38a9533ea7cb5dd4cfe412e45ad098d8c96771d6680bae7d90373edd12`。
- 服务器预定输出 `/data1/decur_runs/BLCA_5Fold_Shared4096_B16_E100_ValPeak5/`。v1 的选轮流程已做合成测试，尚无这套新包的真实五折报告。
- [旧 E100](SHARED4096_RESULTS.md) 固定末轮 C 为 0.687784。[旧 E300](E300_FINAL_RESULTS.md) 末轮 C 为 0.688370。[曲线](results/blca_e300_curves_20261216/README.md) 只有图和部分统计，不能把约 0.696 的估算写成 v1 实测成绩。
