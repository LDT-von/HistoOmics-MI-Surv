# HistoOmics v1 多癌种 B16 基线

从 histoomics-mi-surv-v1.0.0（f576a4d）派生。只使用本页的十癌种包。仓库内 BLCA 包及 SHARED4096_SERVER.md 仅供历史复现。

在服务器独立目录使用原 BLCA 环境，先只做校验和预检。

    pkg=HistoOmics_v1_10Cancer_5Fold_P4096_B16_E100.pyz
    echo "429092a0f5d7c55fde9a90e8b2f2cd609d00ef9446ac5a472b0fcadcefe9e83b  $pkg" | sha256sum -c -
    python -I -B "$pkg" --preflight

预检读取 /data1/decur_runs 下的 HISTOOMICS_10CANCER_5FOLD_20261210 报告和 MULTICANCER_5FOLD_INPUTS 清单，核验五折、训练分箱、输入散列和已完成结果。应有十癌种共 50 折。预检不验证真实 GPU 显存和全部特征内容。出现差异请保留原始文件并报告。

仅在获得训练指令并核对 GPU 空闲后运行第一条。第二张空闲卡可在另一终端使用同一包和输出根目录运行第二条。

    CUDA_VISIBLE_DEVICES=0 python -I -B "$pkg" --run
    CUDA_VISIBLE_DEVICES=1 python -I -B "$pkg" --run

每个进程只使用一张 5090，按折使用 Linux 文件锁。中断后重发相同命令，校验后跳过完整折，未完成折从头开始。残留临时目录保留供检查。所有进程结束后确认总表齐全，否则重发单卡命令补齐。

每癌种独立训练五折。保留 v1 网络、损失、种子、训练折 RNA 标准化和 DSS 分箱。目标批量16，按人数就近确定批数，差额分散至末尾若干批，每批15至17人。BLCA 维持原顺序。每轮均匀无放回取最多4096行，短袋全取，两个视图共享行号，独立增强。部分癌种原始输入以2048行为主。每折100轮，每5轮冻结评分，取最早达到最高验证 C 的点及同轮 NLL，另报固定100轮。验证峰值存在选轮偏差，不访问外测。

输出在 /data1/decur_runs/HistoOmics_v1_10Cancer_5Fold_P4096_B16_E100/ 下。每癌种 fold0 到 fold4 的 curve.csv 各20行，癌种目录有 summary.json，根目录有 summary.csv 和 summary.json。只共享脱敏汇总，不发布权重、患者级结果或数据。

本地合成测试

    python -I -B test_shared4096.py "$pkg"
    python -I -B test_multicancer_queue.py "$pkg"
