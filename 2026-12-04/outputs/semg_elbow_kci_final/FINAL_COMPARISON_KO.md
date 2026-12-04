# 구조·입력 길이 및 문헌 비교

## 800 ms 동일 길이에서의 6개 구조

| 설계 | 모델 | 전체 (ms) | 파라미터 | MAE (°) | RMSE (°) | R² | ≤10° (%) | ≤15° (%) | 특징 (ms) | 순전파 (ms) | 전체 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 고정 폭 | 1D CNN | 800 | 925 | 7.54 | 10.19 | 0.841 | 73.3 | 86.2 | 0.055 | 0.093 | 0.393 |
| 고정 폭 | GRU | 800 | 805 | 6.81 | 9.13 | 0.870 | 76.9 | 88.8 | 0.055 | 0.243 | 0.541 |
| 고정 폭 | LSTM | 800 | 1,069 | 6.68 | 9.07 | 0.870 | 77.5 | 89.0 | 0.057 | 0.138 | 0.448 |
| 고정 폭 | MLP | 800 | 7,393 | 6.61 | 8.94 | 0.875 | 78.3 | 89.7 | 0.053 | 0.051 | 0.343 |
| 고정 폭 | TCN | 800 | 2,197 | 6.95 | 9.49 | 0.859 | 76.1 | 88.2 | 0.055 | 0.199 | 0.495 |
| 고정 폭 | Transformer | 800 | 1,597 | 7.36 | 10.06 | 0.844 | 74.3 | 86.5 | 0.056 | 0.146 | 0.450 |
| 약 1만 개 | 1D CNN | 800 | 9,912 | 7.90 | 10.88 | 0.820 | 71.8 | 84.8 | 0.140 | 0.272 | 1.092 |
| 약 1만 개 | GRU | 800 | 10,071 | 7.63 | 10.27 | 0.836 | 73.0 | 85.9 | 0.142 | 0.789 | 1.623 |
| 약 1만 개 | LSTM | 800 | 9,946 | 7.37 | 10.17 | 0.838 | 74.5 | 86.0 | 0.133 | 0.355 | 1.140 |
| 약 1만 개 | MLP | 800 | 9,983 | 7.51 | 10.22 | 0.833 | 73.8 | 85.7 | 0.140 | 0.155 | 0.967 |
| 약 1만 개 | TCN | 800 | 9,802 | 7.92 | 10.89 | 0.813 | 72.1 | 84.4 | 0.138 | 0.981 | 1.811 |
| 약 1만 개 | Transformer | 800 | 10,507 | 8.22 | 10.98 | 0.814 | 69.8 | 83.6 | 0.138 | 0.387 | 1.250 |

피험자 10명, 고정 폭 3시드 및 통제 2시드. 시간은 배치 1, CPU 1스레드의 준비 버퍼 이후 중앙값. 두 패널의 학습 자원 및 계측 세션이 다르므로 패널 간 비용 배수 비교는 제한적이다. 예산 통제에서는 400·800·1,500 ms에서 75% 달성 조건이 없었고 6×3 상호작용 RMS는 0.593°였다.

## 최종 후보 16개 구성의 시험 점수

| 입력 | 전체 (ms) | 기본창 (ms) | 파라미터 | MAE (°) | RMSE (°) | RMSE SD (°) | ≤10° (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 공통 블록 | 400 | 400 | 4,321 | 6.83 | 9.42 | 1.37 | 76.7 |
| 과거 특징 연결 | 400 | 200 | 57,985 | 6.62 | 9.06 | 1.29 | 77.8 |
| 과거 특징차 | 400 | 200 | 57,985 | 6.88 | 9.47 | 1.53 | 76.7 |
| 129개 단일창 | 400 | 400 | 24,961 | 6.65 | 9.11 | 1.30 | 77.6 |
| 공통 블록 | 600 | 600 | 5,857 | 6.75 | 9.24 | 1.65 | 77.1 |
| 과거 특징 연결 | 600 | 400 | 57,985 | 6.49 | 8.78 | 1.44 | 78.5 |
| 과거 특징차 | 600 | 400 | 57,985 | 6.74 | 9.21 | 1.61 | 77.2 |
| 129개 단일창 | 600 | 600 | 24,961 | 6.64 | 9.02 | 1.40 | 77.5 |
| 공통 블록 | 800 | 800 | 7,393 | 6.61 | 8.94 | 1.90 | 78.3 |
| 과거 특징 연결 | 800 | 600 | 57,985 | 6.57 | 8.82 | 1.70 | 77.9 |
| 과거 특징차 | 800 | 600 | 57,985 | 6.49 | 8.78 | 1.76 | 78.8 |
| 129개 단일창 | 800 | 800 | 24,961 | 6.72 | 9.08 | 1.79 | 77.3 |
| 공통 블록 | 1000 | 1000 | 8,929 | 6.50 | 8.76 | 2.11 | 78.9 |
| 과거 특징 연결 | 1000 | 800 | 57,985 | 6.70 | 9.03 | 2.03 | 77.5 |
| 과거 특징차 | 1000 | 800 | 57,985 | 6.63 | 8.98 | 1.87 | 77.7 |
| 129개 단일창 | 1000 | 1000 | 24,961 | 6.71 | 9.07 | 1.71 | 77.3 |

내부 선택표를 확정한 뒤 같은 시험 폴드·3시드로 계산한 기술 통계이다. 이 표의 최저값은 최종 절차의 점수를 대체하지 않는다. 같은 800 ms와 57,985개의 특징차−단순 연결 ΔRMSE −0.15° [−0.55, +0.25], Holm p=1.000.

## 목표별 최초 시험 길이

| 구조 | 70% | 75% | 80% | 85% | 90% |
| --- | --- | --- | --- | --- | --- |
| 1D CNN | 250 (99.9%) | 500 (64.8%) | 미달 (0.4%) | 미달 (0.0%) | 미달 (0.0%) |
| GRU | 250 (99.9%) | 500 (87.8%) | 미달 (23.8%) | 미달 (0.1%) | 미달 (0.0%) |
| LSTM | 250 (99.9%) | 600 (87.7%) | 미달 (25.6%) | 미달 (0.1%) | 미달 (0.0%) |
| MLP | 200 (100.0%) | 400 (93.4%) | 미달 (36.8%) | 미달 (0.5%) | 미달 (0.0%) |
| TCN | 250 (99.9%) | 400 (87.0%) | 미달 (24.1%) | 미달 (0.1%) | 미달 (0.0%) |
| Transformer | 250 (98.1%) | 1500 (63.1%) | 미달 (4.5%) | 미달 (0.0%) | 미달 (0.0%) |

각 칸은 ms와 10명 재표집에서 해당 격자 내에 한 번이라도 목표를 충족한 비율이다. 피험자 평균 기준이며 추정된 생리적 최소값이 아니다. MAE, RMSE, 5°·15°·20° 기준 및 개인 다수 달성은 [별도 민감도 표](../semg_elbow_validation/threshold_sensitivity.csv)에 있다.

## 선행연구 비교


검색 기준일은 2026년 12월 4일(한국 시간)이다. 이전 원문 점검의 DOI와 참고 표를 다시 대조하고, 연속 팔꿈치 각도 추정과 `window length`, `user-independent / LOSO`, `inference / computation`, `parameter count`, `Mamba / temporal convolution`을 조합해 추가 검색했다. 출판사, PubMed/PMC, JMLR, arXiv, 저자 기관 저장소와 참조문헌을 사용했다. 학회 발표 페이지는 발표 사실과 초록의 범위에서만 반영했다. 표의 미보고는 확인한 원문에서 해당 분석을 발견하지 못한 경우이고, 미확인은 전문 접근 제한 또는 절차의 불명확성을 뜻한다. 비교 연구의 최초성을 판단할 수 있는 모든 색인·유료 원문을 검색한 것은 아니다. [이전 원문 감사와 시간·오차 상세표](../SEMG_elbow_literature_novelty_review.md)

| 연구와 1차 근거 | 실제 대상과 입력 | 모델×복수 길이 / 새 피험자 | 파라미터·시간 및 분석 범위 |
|---|---|---|---|
| **Zhou, Liang, Lu, Zhang, Zhang, Zhao**, *Continuous Estimation Algorithm of Elbow Joint Angle Based on Mamba Model*, 온라인 2025-10-24, LNCS 16076 권호 2026, pp. 599–610. [공개 초록·DOI](https://doi.org/10.1007/978-981-95-2101-2_49) · [Crossref 서지](https://api.crossref.org/works/10.1007/978-981-95-2101-2_49) | 8명, 팔꿈치 단일·다중 각도, **sEMG+IMU 융합**. 다채널 센서. 채널 수·창 길이 수치 미확인. | Mamba/LSTM/GRU 비교와 가변 창 길이·예측 선행시간 실험이 초록에 있다. 세 구조 모두의 완전 교차와 피험자 분리 방식은 전문 접근 제한으로 미확인. | RMSE·R²를 보고. 실측 추론 시간, 파라미터 수, 통계적 상호작용 및 임계값별 최소 길이 분석은 미확인. **창 길이와 모델을 한 연구에서 함께 다룬 직접 근접 사례**로 포함했다. |
| **Li, Guo, Bu, Wang 2023**, *A Two-Stage GA-Based sEMG Feature Selection Method for User-Independent Continuous Estimation of Elbow Angles*. [저자 PDF, §§II–IV, Tables I, VI, VIII–X](https://www.guolab.org/Papers/2023/A%20Two-Stage%20GA-based%20sEMG%20Feature%20Selection%20Method%20for%20User-Independent%20Continuous%20Estimation%20of%20Elbow%20Angles.pdf) · [DOI](https://doi.org/10.1109/TIM.2023.3276522) | 직접 수집 6명, Myo 8채널에서 CH1/4/7의 **3채널** 선택, sEMG 200 Hz·각도 20 Hz. 기본창 250 ms, 이동 100 ms. 15개 특징과 32개 은닉 유닛의 BPNN, 예측에 8점 평활화도 사용. 인과 방향과 전체 참조 길이는 미확인. | 6명 교대 홀드아웃을 명시. 모델링 5명 내부에서 70/15/15를 쓰고, F 홀드아웃 예시의 MAE가 14.4329→8.9542라고 보고. 창 길이 적응은 후속 과제로 남김. | 특징 선택 전후 및 다른 방법 비교. 통계 분석은 있으나 구조×길이 상호작용이나 임계값별 최소 길이 분석은 확인되지 않음. 전체 학습 가능 파라미터 수와 실측 추론 시간 미보고. |
| **Liu, Wang, Liang, Lou, Wang, Liu 2023**, *SE-TCN network for continuous estimation of upper limb joint angles*. [출판사 PDF pp. 3239–3244, 3253–3255, Table 4, Fig. 17](https://aimspress.com/aimspress-data/mbe/2023/2/PDF/mbe-20-02-152.pdf) · [DOI](https://doi.org/10.3934/mbe.2023152) | 10명, 팔꿈치·어깨, 16채널 장비 중 표에 나오는 sEMG 전극 **6채널**, 1,500 Hz. 특징창 100 ms, 이동 1샘플. 전체 참조 길이 미확인. | BP·LSTM·SE-TCN. 70/20/10 분할로 팔꿈치 RMSE 8.479/7.168/5.353을 보고. 피험자 완전 분리 LOSO 근거 미확인. 고정 특징창으로 허용오차 목표별 최소 길이 분석은 확인되지 않음. | Fig. 17은 **학습 시간** 비교. 실측 순전파·파라미터 개수·구조×창 상호작용은 확인되지 않음. |
| **Lin et al.**, *A linear-attention based network for estimating continuous upper limb movement from surface electromyography*, 2025 온라인·2026 권호. [Methods](https://www.nature.com/articles/s41598-025-30665-3) · [Tables 6–7](https://www.nature.com/articles/s41598-025-30665-3/tables/7) | 8명, 8채널, 어깨·팔꿈치 4개 각도. RMS 100 ms와 스텝 0.5 ms, attention 입력 시퀀스 100 ms 문구는 서로 다른 시간 정의. | MLP·TCN·LSTM·DABD·LABD 5종에 LOSO. 모델별 여러 길이의 완전 교차, 목표별 최소 길이나 그 상호작용 검정 미보고. | CPU·GPU·Raspberry Pi 실측 **추론** 비교가 있음. Params 열은 **MB**, 파라미터 개수가 아님. |
| **Gao et al. 2019**, *sEMG-angle estimation using feature engineering techniques for least square support vector machine*. [원문 §§2.6–3.1, Fig. 7, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC6598017/) | 팔꿈치가 아닌 손목 굴곡각, 5명, 1채널·1,024 Hz. 선정한 특징창 250샘플(약 244 ms), 재표본화 이동 30샘플. | LSSVM과 RBF의 특징공학 전후 비교. 길이×시차 탐색은 LSSVM. 완전 LOSO, 모델×길이 상호작용 및 최소 길이 분석 미보고. | 실행 0.053 s는 약 12.3초 분량의 12,600 샘플 처리 시간. MATLAB 2014b, 파라미터 개수 미보고. |
| **Xiao et al. 2018**, *Continuous estimation of joint angle from electromyography using multiple time-delayed features and random forests*. [DOI 및 출판 정보](https://doi.org/10.1016/j.bspc.2017.08.015) · [저자기관 초록](https://scholar.hit.edu.cn/en/publications/continuous-estimation-of-joint-angle-from-electromyography-using-) | 팔꿈치 연속각, 건강한 9명·1,000 Hz는 출판사 색인. RF 및 다중 시차 특징 사용. 창·갱신·참조 길이 수치 및 채널 미확인. | 고정 특징창을 사용했다는 색인 근거가 있으며 시차 계수 비교가 있다. 정식 LOSO, 창×모델 및 상호작용은 전문 접근 제한으로 미확인. | MTDF-RF 17.57초 기록의 평균 실행 **0.2642초**. 오차 단위·파라미터·계측 포함 규격·최소 길이 분석 미확인. |
| **Triwiyanto et al. 2017/2018**. [2017 §§2–3, Figs. 3–7](https://doi.org/10.1088/1742-6596/853/1/012014) · [2018 §§2–3, Figs. 2–4](https://doi.org/10.1088/1742-6596/1108/1/012004) | 팔꿈치 이두근 1채널. 2017년 방법 절은 25–250 ms, 1 kg·6/8/12 s 주기. 2018년 4명, **50–500 ms** 및 중첩률. | 2017년 ZC+Butterworth의 창×운동 주기, 2018년 12종 특징과 창·중첩률 비교. 동일 창 격자의 신경망 구조 교차, 새 피험자 LOSO, 목표 기반 최소 길이 분석은 확인되지 않음. | 2017년 RMSE는 %로 보고. 2018년 100 ms에서 MYOP 13.56° ± 3.53°. 모델 파라미터 개수와 실측 추론 시간 미보고. |
| **Ruelas-Estrada et al. 2025**, *A deep learning approach for surface electromyographic signal analysis: toward robotic elbow orthosis control*. [출판사 pp. 38–43, Table 1](https://remus.unison.mx/index.php/remus_unison/article/download/323/334) · [DOI](https://doi.org/10.59420/remus.2.2025.323) | 동일 Toro 10명, 이두·삼두 2채널, 무부하·0–120°, 1,024 Hz. CNN 2층+LSTM 2층. 600 ms, 40 ms 이동. | 단일 고정창. 전체 연결 후 70/20/10. 기록 또는 피험자 배타성 미확인. | MAE 0.0828, RMSE 0.1132의 단위를 확인할 수 없음. 실측 시간·파라미터·최소 길이 미보고. |
| **Han, Chen, Cheng, Zhao 2025**, *Continuous Estimation of sEMG-Based Upper-Limb Joint Angles in the Time–Frequency Domain Using a Scale Temporal–Channel Cross-Encoder*. [원문 pp. 6, 9, 14, Tables 5–6](https://mdpi-res.com/d_attachment/actuators/actuators-14-00378/article_deploy/actuators-14-00378.pdf) · [DOI](https://doi.org/10.3390/act14080378) | 7명, Myo 8채널·200 Hz, 팔꿈치. STFT 특징창 200 ms·스텝 50 ms, 7개 프레임으로 인한 약 500 ms 참조. | 공통 입력 LSTM/BiLSTM/STCCE, 제외 피험자를 검증/시험에 1:1로 사용. 구조×길이·최소 길이 분석 미보고. | GPU 학습 환경은 기재, 단일 추론 시간과 파라미터 개수를 본문에서 확인 못함. STCCE 제외 피험자 MAE 15.53°, RMSE 21.72°. |
| **손가락 LSTM 아카이브 프리프린트 2026**, *Feature extraction for LSTM-based finger-joint angle estimation from sEMG*. [원문 §§2.4, 3.3–3.5](https://arxiv.org/html/2611.02736v1) | NinaPro DB2 12채널·2 kHz, 손가락 연속각. 선택 피험자에서 특징창 300–1200 ms와 스텝 10/50/100 ms. | 피험자별 LSTM 단일 구조. 입력 조건의 정량 교차는 있으나 고정 창×여러 구조×외부 피험자는 해당하지 않음. | RMS 특징 생성+추론 2.4–4.44 ms. 같은 관절과 참조 길이의 근거로 사용하지 않는다. |

가장 중요한 추가 발견은 Zhou 등이 **창 길이 변화와 모델 비교를 이미 한 연구에 포함**했다는 점이다. 따라서 연구 공백을 “입력 시간과 모델을 함께 비교한 첫 연구”로 쓰면 현재 증거와 어긋난다. 방어 가능한 범위는 **동일 2채널 sEMG만을 사용한 공통 끝점·피험자 분할에서 12개 전체 원신호 길이와 6개 구조를 교차하고, 피험자 단위 상호작용과 여러 성능 기준에서의 관측 최소 길이·CPU 비용을 함께 보고했다**는 조건이다. Zhou 전문에서 여섯 조건에 상응하는 분석이 있는지는 판정 보류한다.



## 비교표와 실험 기록

[72개 셀 수치](factorial_72_cells.csv) · [6개 모델 단계별 CPU](six_model_comparison.csv) · [4목적 Pareto](../semg_elbow_factorial/tables/pareto.csv) · [교차·길이·1,000 ms 민감도](../semg_elbow_validation/interaction_audit.json) · [모델별 원 설계와 sEMG 근거](../semg_elbow_validation/MODEL_SELECTION_KO.md)
