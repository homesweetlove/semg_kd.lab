# 2채널 sEMG 팔꿈치 각도 추정 — 새 피험자 평가, 시간 문맥, 개인 데이터 혼합 학습

> 이 폴더는 루트 README의 **6종 지식 증류 연구와 별개의 연구**입니다. 루트의 코드와 결과는 건드리지 않았고, 이 폴더만 추가했습니다.

공개 데이터셋(피험자 10명, 이두근·삼두근 2채널, 1024 Hz)으로 팔꿈치 굴곡·신전 각도를 0~90° 범위에서 추정하고, **피험자 1명씩 제외하고 평가**(leave-one-subject-out, LOSO)하는 실험입니다. 특징 기반 MLP, 릿지 회귀, 파형 CNN, STFT-CNN을 같은 조건에서 비교하고, 직전 윈도우를 입력에 넣는 **시간 문맥**과 개인 데이터를 쓰는 방식(소량 보정, 같은 사람만 학습, 다른 사람과 혼합 학습)을 검증합니다.

## 데이터

| 항목 | 내용 |
|---|---|
| 출처 | A. Toro-Ossaba, J. C. Tejada, "EMG elbow dataset", Zenodo, 2023 — <https://zenodo.org/records/7946782> |
| 배포 조건 | CC BY 4.0 (출처를 밝혀야 함) |
| 사용한 부분 | 굴곡·신전 60개 기록 = 피험자 10명 × 부하 3종(무게추 없음, 3 lb, 5 lb) × train·test 파일 |
| 정답 각도 | 장비(Shimmer3)에 내장된 IMU로 추정한 값 (측정 장비가 아님) |

**데이터 파일은 이 저장소에 없습니다.** 루트 `.gitignore`가 `*.npz`를 제외하고, 원본은 위 Zenodo에서 받을 수 있습니다. 코드는 아래 두 파일이 들어 있는 폴더를 환경변수 `TORO_DATA_DIR`로 가리켜야 합니다.

- `toro_20_450Hz.npz` — 20–450 Hz로 필터링한 파형(`emg`), 각도(`angle_deg`), 기록 이름(`trial`), 피험자(`person`), 기록 경계(`emg_offsets`), 윈도우 목록(`window_trial`, `window_end_sample`, `window_angle_deg`, `window_target_deg`) 등
- `toro_split_721/split_indices.npz` — 고정 7:2:1 분할 인덱스(LOSO 스크립트도 불러오기만 하고 쓰지는 않음)

**이 두 파일을 Zenodo 원본에서 만드는 전처리 스크립트는 이 폴더에 없습니다.** 알려진 처리 방식은 다음과 같고, 필터의 종류와 차수는 확인하지 못했습니다.
- 20–450 Hz 대역통과
- 윈도우: 예측 시점 직전 600 ms(614샘플), 명목 100 ms 간격, 각 기록의 첫 윈도우는 3초 이후
- **각도가 0~90°인 시점만 사용** (원본 각도는 최대 135.6°이며 기록 시간의 22.2%가 90°를 넘어 제외됨)
- 7칸 분류 정답은 가장 가까운 15° 단위로 반올림한 값

## 결과 요약

새 피험자 평가, 피험자 10명 평균 ± 표준편차. 윈도우 600 ms. MLP 계열은 시드 3개, CNN은 시드 1개(튜닝하지 않음).

| 모델 | RMSE (°) | MAE (°) | R² | ±10° 이내 | ±15° 이내 |
|---|---|---|---|---|---|
| 릿지 회귀 | 10.66 ± 1.58 | 8.36 ± 1.20 | 0.826 | 68.1% | 84.4% |
| STFT-CNN | 10.06 ± 2.46 | 7.29 ± 2.01 | 0.839 | 74.7% | 85.9% |
| 파형 CNN | 9.02 ± 0.88 | 6.66 ± 0.77 | 0.876 | 76.7% | 89.1% |
| 특징 + MLP | 8.36 ± 1.30 | 6.14 ± 1.13 | 0.893 | 80.4% | 91.3% |
| **특징 + MLP + 시간 문맥** | **7.53 ± 1.48** | **5.60 ± 1.19** | **0.912** | **83.5%** | **93.8%** |

- 시간 문맥(직전 윈도우 2개와의 특징 차이)은 MLP 대비 평균 −0.83°, 10명 중 9명 개선(짝지은 정확 윌콕슨 p = 0.006).
- 출력 평활화(최근 3·5·10개 평균)는 RMSE를 11.99 / 17.72 / 27.24°로 **악화**시켰고, 소량 보정(2.5~10초)도 7.53°를 7.7~8.1°로 **악화**시켰습니다.
- 개인 데이터(대상자의 test 파일 기준): 같은 사람만 학습 9.69° → 다른 사람만 7.59° → (통제) 7.49° → **다른 사람 + 대상자 train 파일 6.80°**. 혼합 학습은 통제보다 평균 0.70° 낮고 9/10명 개선(p = 0.010).
- 정답 각도(15° 단위 반올림)별 7칸 정확 일치는 90° 클래스가 30.4%로 가장 낮고 15° 클래스가 76.5%로 가장 높습니다(`toro_loso_benchmark/per_angle.md`).
- 7칸 정확 일치(전체, 피험자 평균): 시간 문맥 없는 MLP 58.2%, 시간 문맥 61.1% (`toro_loso_benchmark_rebin/`).
- 윈도우 하나의 추론: 특징 계산 약 0.60 ms + MLP 약 0.03 ms (PC CPU, 파이썬).

## 파일 구성

| 스크립트 | 하는 일 | 결과 |
|---|---|---|
| `eval_toro_loso_benchmark.py` | LOSO 비교(릿지, MLP, 시간 문맥, 평활화, CNN) | `toro_loso_benchmark/loso_*.json` |
| `make_loso_table.py` | 위 결과를 표와 윌콕슨 검정으로 정리 | `toro_loso_benchmark/table.md` |
| `eval_toro_ablation.py` | 문맥 길이, 윈도우 길이, 특징 그룹 ablation | `abl_*.json`, `ablation_table.md` |
| `eval_toro_dataset_split.py` | 같은 사람 학습 대 새 피험자 (test 파일 기준) | `dataset_split*.{json,md}` |
| `eval_toro_mixed_training.py` | 다른 사람 + 대상자 train 파일 혼합 학습 | `mixed_training*.{json,md}` |
| `eval_toro_control.py` | 통제 실험(조기 종료 기준만 맞춤) | `control*.{json,md}` |
| `eval_toro_calibration.py` | 소량 데이터 보정 | `calibration*.{json,md}` |
| `eval_toro_per_angle.py` | 각도별 정확도, 혼동행렬, 추론 시간 | `per_angle.md` |
| `make_figures.py` | 한글 라벨 그림 5개(분석용). 5번 그림의 예측 시계열 캐시(`figures/fig5_predictions.npz`)도 만듭니다 | `figures/` |
| `make_figures_en.py` | 영문 라벨 그림 5개(논문 수록본, 단 너비 약 8.3 cm·전폭 약 17 cm, 흑백 인쇄에서도 구분되는 색). 캐시가 없으면 `make_figures.py`를 먼저 실행합니다 | `figures_en/` |
| `train_toro_features_mlp.py` | 윈도우·특징 생성과 MLP 학습의 공용 코드 | – |
| `train_toro_stft_cnn.py` | STFT 계산 함수 (STFT-CNN이 사용) | – |

## 재현

환경: Python 3.14.7, numpy 2.5.3, torch 2.14.0+cpu, matplotlib 3.11.2 (`requirements.txt`). 아래 시간은 실험에 쓴 PC(CPU) 기준입니다. 스크립트 사이에 순서 의존이 있으므로 위에서부터 차례로 실행하세요. 한국어 출력이 깨지지 않도록 `PYTHONUTF8=1`을 켜는 것이 좋습니다.

```powershell
$env:TORO_DATA_DIR = "데이터 폴더 경로"
$env:PYTHONUTF8 = "1"
python eval_toro_loso_benchmark.py --models ridge,mlp        # 약 4분
python eval_toro_loso_benchmark.py --models mlp_ctx --smooth ""   # 약 4분
python eval_toro_loso_benchmark.py --models wave_cnn,stft_cnn # 약 15분
python make_loso_table.py
python eval_toro_ablation.py                                  # 약 30분
python eval_toro_dataset_split.py                             # 약 7분
python eval_toro_mixed_training.py                            # 약 11분
python eval_toro_control.py                                   # 약 4분
python eval_toro_calibration.py --cs 25,50,100                # 약 10분
python eval_toro_per_angle.py                                 # 약 4분
python make_figures.py
python make_figures_en.py
```

스크립트는 결과를 이 폴더의 `toro_loso_benchmark/`에 저장하므로, 이 폴더에서 실행해야 합니다. 시드를 고정했지만 CPU와 라이브러리 버전에 따라 소수 셋째 자리 이후는 달라질 수 있습니다.

## 알려진 한계와 주의

- **평가 범위는 0~90°입니다.** 각도가 90°를 넘는 구간은 윈도우에 없어서 최대 굴곡 근처의 성능은 알 수 없습니다. 각 기록의 처음 3초도 평가에 없습니다.
- 피험자 10명, 굴곡·신전 한 가지 운동, 정답이 IMU 추정값입니다.
- 데이터셋의 train 파일과 test 파일이 같은 세션일 수 있어, 혼합 학습의 개선은 낙관적일 수 있습니다.
- CNN은 하이퍼파라미터를 조정하지 않았고 시드가 1개입니다.
- 비교와 ablation을 여러 번 수행했으므로 다중 비교를 고려해야 합니다(ablation 9회에서 확실한 차이는 p < 0.006).
- **정정 사항:** 일부 초기 실행은 7칸 분류의 정답을 가장 가까운 15° 단위가 아니라 **내림**으로 계산했습니다. 그 값(`exact7`, `adjacent7`)은 틀렸으므로 결과 파일에서 제거했습니다. 올바른 값은 `toro_loso_benchmark_rebin/loso_mlp_mlp_ctx.json`의 `summary_rounded_labels`와 `per_angle.md`에 있습니다. RMSE, MAE, R², ±10°·±15° 이내 비율은 이 문제와 무관합니다.
- 결과 JSON에 들어 있던 모델별·피험자별 점수는 위 정정 외에는 실행 직후 값 그대로입니다.

## 출처

데이터셋을 쓰는 경우 위 Zenodo 자료를 인용해 주세요. 같은 데이터셋으로 팔꿈치 각도를 회귀한 선행 연구로 Ruelas-Estrada 외, REMUS 14 (2025)가 있으며, 평가 방식이 달라 수치를 직접 비교할 수 없습니다.
