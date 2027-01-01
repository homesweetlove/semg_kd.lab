<p align="center">
  <a href="./README.md">English</a> |
  <strong>한국어</strong> |
  <a href="./README.ja.md">日本語</a> |
  <a href="./README.zh-CN.md">简体中文</a> |
  <a href="./README.es.md">Español</a> |
  <a href="./README.de.md">Deutsch</a> |
  <a href="./README.fr.md">Français</a>
</p>

# 지식 증류를 이용한 sEMG 팔꿈치 각도 추정

[결과 CSV](results/six-family/comparison.csv) · [재현](docs/REPRODUCIBILITY.md) · [CI](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml) · [대화형 비교](https://homesweetlove.github.io/work.html#semg)

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14.0-EE4C2C?logo=pytorch&logoColor=white)](semg_distillation_study/environment_versions.json)
[![sEMG](https://img.shields.io/badge/sEMG-elbow%20angle-0A7F8C)](semg_distillation_study/FEATURE_CONTRACT.md)
[![Knowledge Distillation](https://img.shields.io/badge/Knowledge%20Distillation-6%20families-6F42C1)](results/six-family/README.md)
[![Verify archived metrics](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml/badge.svg)](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml)

4채널 표면 EMG로부터 팔꿈치 각도를 회귀할 때, 직접 학습과 동일 계열 지식 증류를 참가자 단위로 비교합니다.

각 계열은 큰 교사, 레이블만으로 학습한 작은 학생, 교사 예측으로 학습한 동일한 작은 학생으로 평가합니다. 증류 가중치는 0.5로 고정합니다.

## 실험 파이프라인

```mermaid
flowchart TD
    raw["원시 4채널 sEMG<br/>이두 단두/장두, 삼두 장두/외측"]
    prep["전처리<br/>20-450 Hz 인과 대역통과<br/>200 ms RMS, MAV, 평균 절대 차분<br/>100 ms 간격의 21 x 12 로그 특징 이력"]
    cv["참가자 단위 CV<br/>30명, 5개 분할<br/>학습 24 / 보류 6"]
    teachers["고정 분할 교사<br/>GRU, MLP, Transformer, LSTM, TCN, CNN1D"]
    direct["작은 학생<br/>직접 학습, 가중치 0.0"]
    kd["작은 학생<br/>지식 증류, 가중치 0.5"]
    eval["평가<br/>사람 매크로 MAE/RMSE<br/>짝지은 KD 효과<br/>CPU 추론 시간"]

    raw --> prep --> cv --> teachers
    teachers --> direct
    teachers --> kd
    direct --> eval
    kd --> eval
```

입력은 원시 전압이 아니라 추출된 특징입니다. 각 시퀀스는 `[N, 21, 12]`이며, 100 ms 간격의 2.0 s 인과 이력입니다. 정규화는 각 분할의 학습 참가자 24명에 맞춰 적합합니다. 전체 열 순서와 단위는 [FEATURE_CONTRACT.md](semg_distillation_study/FEATURE_CONTRACT.md)에 있습니다.

| 설정 | 값 |
|---|---|
| 원본 데이터 | [Mechtenberg et al. (2023)](https://doi.org/10.57720/2290), 개발 참가자 30명 |
| 분할 | 참가자 단위 5개 분할; 각 사람은 한 번 보류 |
| 학생 seed | `20261113`, `20261129`, `20261207` |
| 증류 손실 | 표준화된 각도에 대해 `0.5 * MSE(label) + 0.5 * MSE(teacher)` |
| 학습 | AdamW, lr `0.001`, batch `512`, 최대 12 epoch, patience 4 |
| 학생 조건 | 180 = 6 families × 5 folds × 3 seeds × 2 weights |
| 적합 | 신규 90 (LSTM, TCN, CNN1D) + 검증 후 재사용 90 (GRU, MLP, Transformer) |
| 범위 | 고정 분할 교사를 사용한 개발 CV. 독립 시험은 수행하지 않음. |

체크포인트 선택과 점수 계산에 동일한 개발 분할을 사용했습니다. 이 수치는 독립 시험 결과가 아닙니다.

## 검증된 실험 결과

[`scripts/verify_results.py`](scripts/verify_results.py)로 학생 행 1,080개, 교사 행 180개, 시간 로그 210개에서 다시 계산했습니다. MAE 감소는 직접 MAE에서 증류 MAE를 뺀 값입니다. 양수는 증류에 유리합니다.

| Family | Teacher MAE | Direct MAE | Distilled MAE | MAE reduction | Distilled CPU median |
|---|---:|---:|---:|---:|---:|
| GRU | 18.268° | 18.372° | **18.155°** | +0.217° | 0.317 ms |
| MLP | 18.576° | 18.375° | 18.267° | +0.108° | 0.028 ms |
| Transformer | 18.632° | 18.763° | 18.401° | **+0.362°** | 0.139 ms |
| LSTM | 19.154° | 18.835° | 18.669° | +0.166° | 0.119 ms |
| TCN | 19.215° | 18.522° | 18.529° | −0.007° | 0.206 ms |
| CNN1D | 19.823° | 19.808° | 19.680° | +0.128° | 0.064 ms |

다섯 계열은 평균적으로 개선되었습니다. TCN은 약간 나빠졌습니다. GRU의 증류 MAE가 가장 낮았습니다. Transformer의 짝지은 이득이 가장 컸습니다.

| Family | Direct → distilled RMSE | Individual 95% CI | Bonferroni 95% CI | People improved | Teacher / distilled params | Teacher → distilled speedup |
|---|---:|---:|---:|---:|---:|---:|
| GRU | 23.478° → 23.228° | [+0.045, +0.382] | [−0.018, +0.442] | 20/30 | 153,729 / 2,761 | 2.59× |
| MLP | 23.563° → 23.491° | [−0.102, +0.309] | [−0.172, +0.379] | 17/30 | 97,793 / 8,641 | 1.09× |
| Transformer | 24.053° → 23.597° | [+0.121, +0.602] | **[+0.030, +0.692]** | 23/30 | 269,441 / 9,665 | 2.29× |
| LSTM | 23.968° → 23.830° | [−0.007, +0.315] | [−0.071, +0.356] | 23/30 | 204,929 / 3,673 | 2.67× |
| TCN | 23.776° → 23.792° | [−0.168, +0.157] | [−0.215, +0.220] | 13/30 | 154,369 / 3,169 | 3.97× |
| CNN1D | 25.070° → 24.879° | [−0.160, +0.381] | [−0.257, +0.449] | 18/30 | 45,121 / 1,161 | 1.26× |

구간은 세 학생 seed를 평균한 뒤의 사람 단위 부트스트랩이며, 고정 교사와 개발 분할에 조건부입니다. 여섯 계열에 대한 Bonferroni 보정 후, Transformer 구간만 0을 포함하지 않습니다.

CPU 시간은 모델 순전파만 포함합니다: 4 threads, float32, batch 1, warmup 30회 + 측정 반복 200회. 보고 값은 체크포인트별 중앙값의 중앙값입니다. 센서 수집과 특징 추출은 제외합니다. 1.09–3.97× 속도 향상은 교사 대비 학생 크기 효과입니다. 증류는 같은 크기의 직접 학생과 비교해 점수를 매깁니다.

![여섯 계열의 각도 오차, 짝지은 증류 효과, CPU 추론 시간](results/six-family/six_family_comparison.png)

전체 MAE/RMSE, 구간, 시간, 학습 단계 비용: [results/six-family/README.md](results/six-family/README.md).

## 빠른 시작 / 재현성

공개 클론: 보관된 표를 다시 계산합니다. 특징 배열이나 체크포인트는 필요하지 않습니다.

```sh
python -m pip install numpy==2.3.5
python scripts/verify_results.py
python -m unittest discover -s scripts -p test_holdout.py -v
```

예상 검증 줄:

```text
Verified six families: 1,080 student and 180 teacher metric rows, paired intervals, and 210 timing logs.
```

CI는 Python 3.12에서 같은 명령을 실행합니다. 원래 학습 환경은 Windows, Python 3.14.7, PyTorch 2.14.0+cpu, NumPy 2.5.3이었습니다 ([environment_versions.json](semg_distillation_study/environment_versions.json)).

재학습에는 로컬 아카이브 `SEMG_SIX_FAMILY_FULL.zip` (SHA-256 `9ac6424b4798c5a22e4df997d5a155fd34430e92c2e35ec2e3c914612e4fb8e4`)이 필요합니다. 압축을 푼 뒤, 해당 아카이브의 `semg_distillation_study` 폴더에서 다음을 실행하세요:

```sh
python -B run_six_family.py
python -B audit_six_family.py
python -B report_six_family.py
python -B verify_six_family_examples.py
```

보류 ID 중복 검사는 동일한 숫자 연구 ID를 재사용하는 코호트에만 해당합니다. ID 파일은 저장소 밖에 두세요:

```sh
python scripts/check_holdout.py ../candidate_ids.txt --expected 10
```

20명 코호트에는 `--expected 20`을 사용하세요. 이 검사는 ID 중복만 확인합니다.

세부 사항, 아카이브 해시, 남은 독립 시험 단계: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## 저장소 구조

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

## 별도 연구

이 페이지의 표는 Mechtenberg et al. (2023)과 참가자 단위 개발 CV를 사용합니다. [Toro 연구](2026-12-04/README.md)와 [`toro_elbow_angle_kci/`](toro_elbow_angle_kci/README.md)는 다른 데이터셋, 채널, 평가 프로토콜을 사용합니다. 그 오차는 해당 보고서에서 다룹니다.

## 데이터

개발 특징은 공개된 Mechtenberg, Grimmelsmann, Meyer, and Schneider (2023) 기록에서 옵니다: [doi:10.57720/2290](https://doi.org/10.57720/2290). 데이터셋은 CC BY 4.0으로 배포됩니다. 저장소 소프트웨어 라이선스 파일은 없습니다.

## 인용

보관된 비교를 사용하는 경우, 이 저장소와 원본 데이터셋을 인용하세요:

```text
Mechtenberg M, Grimmelsmann N, Meyer HG, Schneider A.
Surface Electromyographic Recordings of the Biceps and Triceps Brachii
for Various Postures, Motion Velocities and Load Conditions.
FH Bielefeld; 2023. doi:10.57720/2290
```
