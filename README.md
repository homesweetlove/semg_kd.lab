<p align="center">
  <strong>English</strong> |
  <a href="./README.ko.md">한국어</a> |
  <a href="./README.ja.md">日本語</a> |
  <a href="./README.zh-CN.md">简体中文</a> |
  <a href="./README.es.md">Español</a> |
  <a href="./README.de.md">Deutsch</a> |
  <a href="./README.fr.md">Français</a>
</p>

# sEMG elbow-angle estimation with knowledge distillation

[Results CSV](results/six-family/comparison.csv) · [Reproduction](docs/REPRODUCIBILITY.md) · [CI](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml) · [Interactive comparison](https://homesweetlove.github.io/work.html#semg)

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14.0-EE4C2C?logo=pytorch&logoColor=white)](semg_distillation_study/environment_versions.json)
[![sEMG](https://img.shields.io/badge/sEMG-elbow%20angle-0A7F8C)](semg_distillation_study/FEATURE_CONTRACT.md)
[![Knowledge Distillation](https://img.shields.io/badge/Knowledge%20Distillation-6%20families-6F42C1)](results/six-family/README.md)
[![Verify archived metrics](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml/badge.svg)](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml)

Participant-level comparison of direct training versus same-family knowledge distillation for elbow-angle regression from four-channel surface EMG.

Each family is evaluated as a large teacher, a small student trained on labels only, and the same small student trained with teacher predictions. Distillation uses a fixed weight of 0.5.

## Experimental pipeline

```mermaid
flowchart TD
    raw["Raw 4-channel sEMG<br/>biceps short/long, triceps long/lateral"]
    prep["Preprocessing<br/>20-450 Hz causal bandpass<br/>200 ms RMS, MAV, mean abs. difference<br/>21 x 12 log-feature history at 100 ms"]
    cv["Participant-level CV<br/>30 people, 5 folds<br/>24 train / 6 held out"]
    teachers["Fixed fold teachers<br/>GRU, MLP, Transformer, LSTM, TCN, CNN1D"]
    direct["Small student<br/>direct training, weight 0.0"]
    kd["Small student<br/>knowledge distillation, weight 0.5"]
    eval["Evaluation<br/>person-macro MAE/RMSE<br/>paired KD effect<br/>CPU inference time"]

    raw --> prep --> cv --> teachers
    teachers --> direct
    teachers --> kd
    direct --> eval
    kd --> eval
```

Inputs are extracted features, not raw voltages. Each sequence is `[N, 21, 12]`: 2.0 s of causal history at 100 ms spacing. Normalization is fit on the 24 training participants of each fold. Full column order and units are in [FEATURE_CONTRACT.md](semg_distillation_study/FEATURE_CONTRACT.md).

| Setting | Value |
|---|---|
| Source data | [Mechtenberg et al. (2023)](https://doi.org/10.57720/2290), 30 development participants |
| Split | 5 participant-level folds; each person held out once |
| Student seeds | `20261113`, `20261129`, `20261207` |
| Distillation loss | `0.5 * MSE(label) + 0.5 * MSE(teacher)` on standardized angles |
| Training | AdamW, lr `0.001`, batch `512`, max 12 epochs, patience 4 |
| Student conditions | 180 = 6 families × 5 folds × 3 seeds × 2 weights |
| Fits | 90 new (LSTM, TCN, CNN1D) + 90 reused after verification (GRU, MLP, Transformer) |
| Scope | Development CV with fixed fold teachers. Independent test not executed. |

The same development folds were used for checkpoint selection and scoring. These numbers are not independent test results.

## Verified experimental results

Recomputed from 1,080 student rows, 180 teacher rows, and 210 timing logs by [`scripts/verify_results.py`](scripts/verify_results.py). MAE reduction is direct MAE minus distilled MAE. Positive values favor distillation.

| Family | Teacher MAE | Direct MAE | Distilled MAE | MAE reduction | Distilled CPU median |
|---|---:|---:|---:|---:|---:|
| GRU | 18.268° | 18.372° | **18.155°** | +0.217° | 0.317 ms |
| MLP | 18.576° | 18.375° | 18.267° | +0.108° | 0.028 ms |
| Transformer | 18.632° | 18.763° | 18.401° | **+0.362°** | 0.139 ms |
| LSTM | 19.154° | 18.835° | 18.669° | +0.166° | 0.119 ms |
| TCN | 19.215° | 18.522° | 18.529° | −0.007° | 0.206 ms |
| CNN1D | 19.823° | 19.808° | 19.680° | +0.128° | 0.064 ms |

Five families improved on average. TCN was slightly worse. GRU had the lowest distilled MAE. Transformer had the largest paired gain.

| Family | Direct → distilled RMSE | Individual 95% CI | Bonferroni 95% CI | People improved | Teacher / distilled params | Teacher → distilled speedup |
|---|---:|---:|---:|---:|---:|---:|
| GRU | 23.478° → 23.228° | [+0.045, +0.382] | [−0.018, +0.442] | 20/30 | 153,729 / 2,761 | 2.59× |
| MLP | 23.563° → 23.491° | [−0.102, +0.309] | [−0.172, +0.379] | 17/30 | 97,793 / 8,641 | 1.09× |
| Transformer | 24.053° → 23.597° | [+0.121, +0.602] | **[+0.030, +0.692]** | 23/30 | 269,441 / 9,665 | 2.29× |
| LSTM | 23.968° → 23.830° | [−0.007, +0.315] | [−0.071, +0.356] | 23/30 | 204,929 / 3,673 | 2.67× |
| TCN | 23.776° → 23.792° | [−0.168, +0.157] | [−0.215, +0.220] | 13/30 | 154,369 / 3,169 | 3.97× |
| CNN1D | 25.070° → 24.879° | [−0.160, +0.381] | [−0.257, +0.449] | 18/30 | 45,121 / 1,161 | 1.26× |

Intervals are person-level bootstrap after averaging the three student seeds, conditional on fixed teachers and the development folds. After Bonferroni correction across six families, only the Transformer interval excludes zero.

CPU times are model forward passes only: 4 threads, float32, batch 1, 30 warmup + 200 measured repeats. Reported values are the median of per-checkpoint medians. Sensor acquisition and feature extraction are excluded. The 1.09–3.97× speedup is the teacher-versus-student size effect. Distillation is scored against the same-size direct student.

![Angle error, paired distillation effect, and CPU inference time for six families](results/six-family/six_family_comparison.png)

Full MAE/RMSE, intervals, timing, and training-stage costs: [results/six-family/README.md](results/six-family/README.md).

## Quickstart / reproducibility

Public clone: recompute the archived tables. No feature arrays or checkpoints are required.

```sh
python -m pip install numpy==2.3.5
python scripts/verify_results.py
python -m unittest discover -s scripts -p test_holdout.py -v
```

Expected verification line:

```text
Verified six families: 1,080 student and 180 teacher metric rows, paired intervals, and 210 timing logs.
```

CI runs the same commands on Python 3.12. The original training environment was Windows, Python 3.14.7, PyTorch 2.14.0+cpu, NumPy 2.5.3 ([environment_versions.json](semg_distillation_study/environment_versions.json)).

Retraining requires the local archive `SEMG_SIX_FAMILY_FULL.zip` (SHA-256 `9ac6424b4798c5a22e4df997d5a155fd34430e92c2e35ec2e3c914612e4fb8e4`). After unpacking, run these from that archive's `semg_distillation_study` folder:

```sh
python -B run_six_family.py
python -B audit_six_family.py
python -B report_six_family.py
python -B verify_six_family_examples.py
```

Holdout ID overlap check, only for cohorts that reuse the same numeric study IDs. Keep the ID file outside the repository:

```sh
python scripts/check_holdout.py ../candidate_ids.txt --expected 10
```

Use `--expected 20` for a 20-person cohort. This checks ID overlap only.

Details, archive hashes, and remaining independent-test steps: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Repository structure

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

## Separate studies

The tables on this page use Mechtenberg et al. (2023) and participant-level development CV. The [Toro study](2026-12-04/README.md) and [`toro_elbow_angle_kci/`](toro_elbow_angle_kci/README.md) use a different dataset, channels, and evaluation protocol. Those errors belong in their own reports.

## Data

Development features come from the public Mechtenberg, Grimmelsmann, Meyer, and Schneider (2023) recordings: [doi:10.57720/2290](https://doi.org/10.57720/2290). The dataset is released under CC BY 4.0. No repository software license file is present.

## Citation

If you use the archived comparison, cite this repository and the source dataset:

```text
Mechtenberg M, Grimmelsmann N, Meyer HG, Schneider A.
Surface Electromyographic Recordings of the Biceps and Triceps Brachii
for Various Postures, Motion Velocities and Load Conditions.
FH Bielefeld; 2023. doi:10.57720/2290
```
