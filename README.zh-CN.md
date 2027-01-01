<p align="center">
  <a href="./README.md">English</a> |
  <a href="./README.ko.md">한국어</a> |
  <a href="./README.ja.md">日本語</a> |
  <strong>简体中文</strong> |
  <a href="./README.es.md">Español</a> |
  <a href="./README.de.md">Deutsch</a> |
  <a href="./README.fr.md">Français</a>
</p>

# 基于知识蒸馏的 sEMG 肘关节角度估计

[结果 CSV](results/six-family/comparison.csv) · [复现](docs/REPRODUCIBILITY.md) · [CI](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml) · [交互式比较](https://homesweetlove.github.io/work.html#semg)

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14.0-EE4C2C?logo=pytorch&logoColor=white)](semg_distillation_study/environment_versions.json)
[![sEMG](https://img.shields.io/badge/sEMG-elbow%20angle-0A7F8C)](semg_distillation_study/FEATURE_CONTRACT.md)
[![Knowledge Distillation](https://img.shields.io/badge/Knowledge%20Distillation-6%20families-6F42C1)](results/six-family/README.md)
[![Verify archived metrics](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml/badge.svg)](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml)

针对由四通道表面 EMG 回归肘关节角度，在参与者层面比较直接训练与同系列知识蒸馏。

每个系列均评估一个大型教师、一个仅用标签训练的小型学生，以及用教师预测训练的同一小型学生。蒸馏权重固定为 0.5。

## 实验流程

```mermaid
flowchart TD
    raw["原始 4 通道 sEMG<br/>肱二头肌短头/长头，肱三头肌长头/外侧头"]
    prep["预处理<br/>20-450 Hz 因果带通<br/>200 ms RMS、MAV、平均绝对差分<br/>100 ms 间隔的 21 x 12 对数特征历史"]
    cv["参与者层面 CV<br/>30 人，5 折<br/>训练 24 / 留出 6"]
    teachers["固定折教师<br/>GRU, MLP, Transformer, LSTM, TCN, CNN1D"]
    direct["小型学生<br/>直接训练，权重 0.0"]
    kd["小型学生<br/>知识蒸馏，权重 0.5"]
    eval["评估<br/>按人宏平均 MAE/RMSE<br/>配对 KD 效应<br/>CPU 推理时间"]

    raw --> prep --> cv --> teachers
    teachers --> direct
    teachers --> kd
    direct --> eval
    kd --> eval
```

输入是提取后的特征，而不是原始电压。每个序列为 `[N, 21, 12]`：以 100 ms 间隔构成的 2.0 s 因果历史。归一化在每一折的 24 名训练参与者上拟合。完整列顺序与单位见 [FEATURE_CONTRACT.md](semg_distillation_study/FEATURE_CONTRACT.md)。

| 设置 | 取值 |
|---|---|
| 源数据 | [Mechtenberg et al. (2023)](https://doi.org/10.57720/2290)，30 名开发参与者 |
| 划分 | 5 个参与者层面折；每人留出一次 |
| 学生 seed | `20261113`, `20261129`, `20261207` |
| 蒸馏损失 | 在标准化角度上使用 `0.5 * MSE(label) + 0.5 * MSE(teacher)` |
| 训练 | AdamW, lr `0.001`, batch `512`, 最多 12 epoch, patience 4 |
| 学生条件 | 180 = 6 families × 5 folds × 3 seeds × 2 weights |
| 拟合 | 新训练 90（LSTM, TCN, CNN1D）+ 核验后复用 90（GRU, MLP, Transformer） |
| 范围 | 使用固定折教师的开发 CV。未执行独立测试。 |

检查点选择与评分使用了相同的开发折。这些数字不是独立测试结果。

## 已核验的实验结果

由 [`scripts/verify_results.py`](scripts/verify_results.py) 从 1,080 条学生记录、180 条教师记录和 210 条计时日志重新计算。MAE 降低量为直接 MAE 减去蒸馏 MAE。正值表示蒸馏更优。

| Family | Teacher MAE | Direct MAE | Distilled MAE | MAE reduction | Distilled CPU median |
|---|---:|---:|---:|---:|---:|
| GRU | 18.268° | 18.372° | **18.155°** | +0.217° | 0.317 ms |
| MLP | 18.576° | 18.375° | 18.267° | +0.108° | 0.028 ms |
| Transformer | 18.632° | 18.763° | 18.401° | **+0.362°** | 0.139 ms |
| LSTM | 19.154° | 18.835° | 18.669° | +0.166° | 0.119 ms |
| TCN | 19.215° | 18.522° | 18.529° | −0.007° | 0.206 ms |
| CNN1D | 19.823° | 19.808° | 19.680° | +0.128° | 0.064 ms |

五个系列平均有所改进。TCN 略有变差。GRU 的蒸馏 MAE 最低。Transformer 的配对增益最大。

| Family | Direct → distilled RMSE | Individual 95% CI | Bonferroni 95% CI | People improved | Teacher / distilled params | Teacher → distilled speedup |
|---|---:|---:|---:|---:|---:|---:|
| GRU | 23.478° → 23.228° | [+0.045, +0.382] | [−0.018, +0.442] | 20/30 | 153,729 / 2,761 | 2.59× |
| MLP | 23.563° → 23.491° | [−0.102, +0.309] | [−0.172, +0.379] | 17/30 | 97,793 / 8,641 | 1.09× |
| Transformer | 24.053° → 23.597° | [+0.121, +0.602] | **[+0.030, +0.692]** | 23/30 | 269,441 / 9,665 | 2.29× |
| LSTM | 23.968° → 23.830° | [−0.007, +0.315] | [−0.071, +0.356] | 23/30 | 204,929 / 3,673 | 2.67× |
| TCN | 23.776° → 23.792° | [−0.168, +0.157] | [−0.215, +0.220] | 13/30 | 154,369 / 3,169 | 3.97× |
| CNN1D | 25.070° → 24.879° | [−0.160, +0.381] | [−0.257, +0.449] | 18/30 | 45,121 / 1,161 | 1.26× |

区间是在对三个学生 seed 取平均之后的按人自助法结果，并以固定教师和开发折为条件。在对六个系列做 Bonferroni 校正后，只有 Transformer 的区间不包含零。

CPU 时间仅覆盖模型前向传播：4 threads, float32, batch 1, 30 次预热 + 200 次测量重复。报告值为各检查点中位数的中位数。传感器采集与特征提取不计入。1.09–3.97× 加速是教师相对学生的规模效应。蒸馏是相对同规模直接学生评分的。

![六个系列的角度误差、配对蒸馏效应与 CPU 推理时间](results/six-family/six_family_comparison.png)

完整 MAE/RMSE、区间、计时与训练阶段成本：[results/six-family/README.md](results/six-family/README.md)。

## 快速开始 / 可复现性

公开克隆：重新计算已归档的表格。不需要特征数组或检查点。

```sh
python -m pip install numpy==2.3.5
python scripts/verify_results.py
python -m unittest discover -s scripts -p test_holdout.py -v
```

预期核验输出行：

```text
Verified six families: 1,080 student and 180 teacher metric rows, paired intervals, and 210 timing logs.
```

CI 在 Python 3.12 上运行相同命令。原始训练环境为 Windows, Python 3.14.7, PyTorch 2.14.0+cpu, NumPy 2.5.3（[environment_versions.json](semg_distillation_study/environment_versions.json)）。

重新训练需要本地归档 `SEMG_SIX_FAMILY_FULL.zip`（SHA-256 `9ac6424b4798c5a22e4df997d5a155fd34430e92c2e35ec2e3c914612e4fb8e4`）。解压后，在该归档的 `semg_distillation_study` 文件夹中运行：

```sh
python -B run_six_family.py
python -B audit_six_family.py
python -B report_six_family.py
python -B verify_six_family_examples.py
```

留出 ID 重叠检查仅适用于复用相同数字研究 ID 的队列。请将 ID 文件放在仓库之外：

```sh
python scripts/check_holdout.py ../candidate_ids.txt --expected 10
```

20 人队列请使用 `--expected 20`。此检查只核对 ID 重叠。

详情、归档哈希以及剩余的独立测试步骤：[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)。

## 仓库结构

```text
.
├── README.md                          English landing page
├── README.ko.md                       Korean landing page
├── README.en.md                       Short English summary
├── docs/
│   ├── REPRODUCIBILITY.md             Table recompute, archives, holdout ID check
│   └── MANUSCRIPT.md                  Research question and remaining independent test
├── results/six-family/                Verified tables, figure, protocol, timing logs
├── scripts/
│   ├── verify_results.py              Recompute MAE/RMSE, intervals, and timings
│   ├── check_holdout.py               Local participant-ID overlap check
│   └── test_holdout.py                Holdout-check unit tests
├── semg_distillation_study/           Training, audit, and reporting code
├── toro_elbow_angle_kci/              Separate 10-person Toro LOSO study
└── 2026-12-04/                        Archived Toro elbow-angle snapshot
```

## 独立研究

本页表格使用 Mechtenberg et al. (2023) 以及参与者层面的开发 CV。[Toro 研究](2026-12-04/README.md) 与 [`toro_elbow_angle_kci/`](toro_elbow_angle_kci/README.md) 使用不同的数据集、通道和评估协议。那些误差应见各自的报告。

## 数据

开发特征来自公开的 Mechtenberg, Grimmelsmann, Meyer, and Schneider (2023) 记录：[doi:10.57720/2290](https://doi.org/10.57720/2290)。该数据集以 CC BY 4.0 发布。仓库中没有软件许可证文件。

## 引用

若使用已归档的比较，请引用本仓库与源数据集：

```text
Mechtenberg M, Grimmelsmann N, Meyer HG, Schneider A.
Surface Electromyographic Recordings of the Biceps and Triceps Brachii
for Various Postures, Motion Velocities and Load Conditions.
FH Bielefeld; 2023. doi:10.57720/2290
```
