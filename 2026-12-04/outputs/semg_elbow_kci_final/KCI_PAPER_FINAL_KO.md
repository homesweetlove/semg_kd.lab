# 표면근전도 기반 팔꿈치 각도 추정에서 신경망 구조와 입력 신호 길이에 따른 정확도 및 계산 효율 분석

**정봉근 · 대구가톨릭대학교**

**Analysis of Accuracy and Computational Efficiency Across Neural Network Architectures and Input Signal Durations for sEMG-Based Elbow Angle Estimation**

**Bonggeun Jung · Daegu Catholic University**

Corresponding author · Bonggeun Jung · zlem8952@cu.ac.kr

13-13, Hayang-ro, Hayang-eup, Gyeongsan-si, Gyeongsangbuk-do, Republic of Korea

## 국문 초록

표면근전도 기반 팔꿈치 각도 추정에서 모델 구조별 신호 길이의 효과를 조사하였다. 공개 Toro 자료의 2채널, 10명, 60개 기록에서 6개 모델과 12개 길이(100–2,000 ms)를 교차하고 피험자별 홀드아웃으로 0–90°를 평가하였다. 구조×길이 RMSE 상호작용의 제곱평균제곱근은 0.475°(조건부 95% 구간 0.383–0.610°)였다. 10° 이내 비율이 평균 75%에 처음 도달한 시험 길이는 400–1,500 ms였다. 내부 검증으로 고른 MLP는 MAE 6.60°, RMSE 8.95°, 10° 이내 78.2%였으며, 준비된 버퍼의 CPU 처리 중앙값은 0.734 ms였다. 이 결과는 동일 코호트에서 구조에 따른 참조 길이와 계산 비용을 비교할 근거를 제시한다.

## Abstract

Surface electromyography (sEMG) can support continuous elbow angle estimation, but the benefit of retaining a longer signal history may depend on the network architecture and on the participant. We crossed six neural network architectures with 12 raw signal durations from 100 to 2,000 ms using 60 recordings from 10 participants in the public Toro dataset. Two sEMG channels, a common feature representation, and matched scoring endpoints were used in leave-one-subject-out evaluation of angles from 0 to 90 degrees. The root-mean-square architecture-by-duration interaction in root-mean-square error (RMSE) was 0.475 degrees, with a conditional participant bootstrap interval of 0.383–0.610 degrees. The first tested duration reaching 75% coverage within 10 degrees ranged from 400 to 1,500 ms across architectures. An MLP selection procedure restricted to the inner validation participant achieved a mean absolute error of 6.60 degrees, an RMSE of 8.95 degrees, and 78.2% coverage within 10 degrees. Median CPU processing time from a prepared raw buffer was 0.734 ms. These cohort-specific results quantify how signal history, accuracy, and computational cost vary across network implementations. Evaluation on an external cohort and measurement of physical device latency remain necessary for deployment claims.

**Keywords** · surface electromyography, elbow angle estimation, signal history, cross-subject generalization, computational cost

## Ⅰ. 서론

굴곡·신전 중인 팔꿈치의 각도를 연속적으로 추정하는 기술은 재활 보조기와 외골격의 입력 신호 설계에 활용된다[1,2]. 표면근전도는 근활성의 시간 변화를 제공하지만 신호 크기와 주파수 성분은 피험자, 전극 부착과 움직임에 따라 달라진다. 보정 자료가 없는 새 피험자에서의 성능을 평가하려면 해당 피험자의 기록을 학습, 정규화 및 모델 선택에서 모두 제외해야 한다[3,4].

신호를 오래 참조하면 근활성의 변화 양상을 관측할 수 있는 반면 장시간 입력은 계산량을 늘리고 이전 동작의 특징을 포함한다. 짧은 입력에서의 손실과 긴 입력에서의 효과는 합성곱의 읽기 방식, 순환 상태 및 어텐션처럼 시간 정보를 결합하는 구조에 의해 달라질 수 있다. 관련 연구는 입력창과 특징을 비교하거나[5–7], 입력 길이와 신경망을 함께 평가하고[8], 고정된 설정에서 여러 모델과 실측 추론 시간을 비교했다[4]. 동일 sEMG 데이터, 끝점 및 피험자 분할에서 길이와 모델의 관계를 정량적으로 비교할 필요가 있다.

본 연구의 질문은 세 가지다. 첫째, 구조에 따라 길이에 대한 오차 곡선이 얼마나 달라지는가. 둘째, 허용오차 목표에 처음 도달하는 시험 길이가 구조별로 어떻게 다른가. 셋째, 이에 필요한 파라미터와 계산 시간은 얼마인가. 동일 길이에서 특징 구성의 효과를 별도로 분석하고, 기록 내 현재·과거 sEMG만으로 입력을 만든 MLP 선택 절차를 평가하였다.

## Ⅱ. 관련 연구

Triwiyanto 등[5]은 이두근 1채널에서 12개 특징, 50–500 ms 창 및 중첩률을 비교했다. 같은 연구진[6]은 창 길이와 동작 주기를 교차했다. Li 등[3]은 3채널의 선택 특징과 역전파 신경망을 250 ms 창과 100 ms 이동으로 구성하고 6명 교대 홀드아웃을 수행했다. Xiao 등[7]은 다중 시간지연 특징과 랜덤 포레스트를 사용했다. 보고된 평균 실행 시간 0.2642초는 약 17.57초 기록 전체 처리 시간이다. Gao 등[9]은 손목 굴곡에서 LSSVM의 창과 정렬 시차를 탐색했고, 약 12.3초 기록에 대한 실행 시간을 보고했다.

Zhou 등[8]은 sEMG와 IMU를 결합하여 Mamba, LSTM 및 GRU를 비교하고 창 길이와 예측 선행시간을 평가했다. 확인한 초록에는 구조별 완전 교차 및 피험자 분할의 세부 정보가 없다. Lin 등[4]은 8명 LOSO에서 MLP, TCN, LSTM 및 두 어텐션 모델을 비교하고 CPU·GPU·ARM 실측치를 보고했다. 표 7의 Params는 MB 단위 저장 크기다. Liu 등[10]은 상지 관절의 BP, LSTM 및 SE-TCN을 비교했으며 그림 17은 학습 시간을 제시한다. Han 등[11]은 동일한 시주파수 입력 조건에서 LSTM, BiLSTM, STCCE를 비교하였다. Ruelas-Estrada 등[12]은 같은 Toro 자료의 무부하 기록을 600 ms/40 ms 격자로 분석하였다. 원문의 MAE 0.0828 및 RMSE 0.1132의 단위와 70/20/10 분할의 피험자 배타성은 확인되지 않았다.

## Ⅲ. 연구 방법

### 1. 데이터 및 인과적 입력 생성

Toro–Tejada 공개 자료[13]에는 10명의 이두근·삼두근 sEMG와 IMU 팔꿈치 각도가 포함되어 있다. 0, 1,360, 2,270 g 부하에서 피험자당 두 기록씩 총 60개 굴곡·신전 기록을 사용했다. 독립 타임스탬프가 제공되지 않아 동일 데이터에 대해 Ruelas-Estrada 등[12]이 보고한 1,024 Hz를 명목 샘플링률로 적용하였다. 전체 원신호 참조 길이 L의 표본 수는 round(1,024 L/1,000)이다.

기록 시작 3초부터 100 ms 격자의 끝점을 원시 신호 길이만으로 생성하고, 각 끝점을 포함해 해당 기록의 최근 원시 샘플을 읽었다. 20–450 Hz Butterworth 대역통과 필터를 2차 섹션으로 적용하고, 각 버퍼의 첫 샘플을 이용해 상태를 초기화하였다. 처리 흐름은 그림 1에 제시한다. 그 뒤 동일 표본 인덱스의 IMU 각도를 연결했다. 학습·검증 및 대표 지표의 평가 범위는 0° 이상 90° 이하로 제한했다. 90°를 넘은 시점에도 입력과 예측 후보를 시간순으로 생성하므로 실제 추론에 참값이 필요하지 않다. 전처리의 시간 의존 범위는 현재 기록의 버퍼로 제한한다.

![그림 1. 신호 전처리와 평가 범위 설정. / Fig. 1. Signal processing and scoring scope.](figures/01_processing_flow.png)

각 모델의 공통 입력은 약 50 ms의 비중첩 블록별 채널당 log RMS, log 평균절대값, log 평균절대 표본차 및 영교차율이다. 채널 2개에서 블록당 8개 값을 계산하였다. 별도 MLP 비교에는 전구간과 3개 하위 구간에 대한 시간·주파수 특징 및 채널 진폭비를 합친 기존 129개 특징도 사용했다. 전체 길이 L이 같을 때 단일창은 L 전체를 사용하고, 시간 문맥 구성은 기본창 L−200 ms와 그보다 100 ms 및 200 ms 앞서 끝나는 두 창으로 구성하였다. 현재 특징과 이전 두 특징을 연결하거나 현재−이전 차를 연결하였다. 두 표현은 현재 특징이 포함되어 서로 복원할 수 있다.

### 2. 모델과 시험 길이

MLP는 블록을 펼쳐 각각 48·24개의 은닉 유닛에 입력하였다. 기존 특징 MLP는 128·64개 유닛을 사용하였다. 1D CNN은 커널 3의 합성곱 두 층으로 국소 특징을 처리하고 마지막 블록과 전 구간 평균을 결합하였다. LSTM 및 GRU는 은닉 폭 12의 마지막 순환 상태를, TCN은 폭 12와 팽창률 1·2·4·8·16의 인과 합성곱 마지막 출력을 사용하였다[14,15]. Transformer는 절대 위치 임베딩과 폭 12의 2헤드 인코더 1층을 사용하였으며, 입력 버퍼의 마지막 위치를 읽었다[16]. 모든 모델의 출력은 연속 각도 스칼라이다. CNN과 Transformer는 이미 확보한 과거 버퍼 내부에서 정보를 결합한다.

100 ms는 선행 RMS/시간영역 특징창과 짧은 대조에, 150 ms는 단기 변화 탐색에, 200 ms는 시주파수 특징창과 연계하기 위해 적용하였다[4–6,10,11]. 250 ms는 Li 및 Triwiyanto의 조건[3,6], 300 ms는 기존 MLP 기본창, 400 ms는 중간점이자 파라미터 대조의 단기점, 500 ms는 Triwiyanto의 상한과 Han의 특징 포괄 길이에 해당한다[5,11]. 600 ms는 동일 데이터 선행연구를, 800 ms는 600 ms 기본창에 과거 2스텝을 합친 길이를 반영했다[12]. 1,000 ms는 기존 MLP 비교와 장시간 성능 변화의 구획으로 정했다. 1,500 ms와 2,000 ms는 장시간 대조점이다. 선행의 특징창 길이와 본 연구의 전체 원신호 길이는 정의를 구분하였다.

고정 폭 비교에서는 6개 모델에 12개 길이를 모두 적용했다. 별도 예산 통제에서는 800 ms에서 5천·1만·3만·6만·10만 개에 가장 가까운 정수 폭을 선택하고, 약 1만 개에서 400·1,500 ms를 추가하였다. 해당 실험에는 공통 2,048개 학습 행과 최대 12 epoch를 적용하였다. 파라미터 수는 학습 가능한 텐서의 원소 수를 합산했다.

### 3. 피험자 분할과 모델 선택

외부 폴드는 10개이며 각 폴드에서 학습 8명, 내부 검증 1명, 시험 1명의 기록을 분리하였다(그림 2). 이때 외부 폴드는 교차검증의 바깥쪽 폴드를 뜻한다. 별도 코호트는 사용하지 않았다. 시험 피험자의 다음 번호를 내부 검증자로 정하고 10번 뒤에는 1번을 적용했다. 정규화 평균과 표준편차는 해당 폴드의 학습 입력에서 계산하였다. 기본 훈련은 AdamW(학습률 0.004, 감쇠 0.001)와 Smooth L1(β=0.10), 배치 512, 최대 20 epoch로 구성하였다. 학습 9 epoch 이후 내부 검증 MAE에 대한 인내 5를 적용하고 최저 검증 오차의 가중치를 사용했다. 기본 실험의 시드는 42, 43, 44이고, 별도 예산 통제의 시드는 42, 43이다.

최종 MLP는 네 입력 표현(공통 블록, 기존 129개 단일창, 과거 특징 연결, 특징차)과 네 길이(400, 600, 800, 1,000 ms)의 16개 구성에서 선택하였다. 폴드별 내부 검증 MAE 3시드 평균을 계산하고 최저 MAE에서 0.10° 이내의 후보 중 전체 길이, 파라미터 수, 검증 MAE 순으로 최소인 구성을 채택하였다. 0.10°는 근소한 내부 점수 차이에서 짧은 입력을 우선하는 선택 규칙이다. 시험 점수는 폴드별 후보를 확정한 후 산출했으며, 시드 간 예측을 앙상블하지 않았다.

![그림 2. 피험자 분리 및 모델 선택. / Fig. 2. Participant-disjoint model selection and evaluation.](figures/02_loso.png)

### 4. 지표와 계산 시간

MAE, RMSE, 결정계수 R², Pearson r 및 절대 오차 5·10·15·20° 이하 비율을 구했다. 피험자·시드별 지표를 산출한 다음 같은 피험자의 시드 평균을 내고, 피험자에 동일 가중치를 부여했다. 각도층은 [0°, 30°], (30°, 60°], (60°, 90°]로 구분하였다. 95% 구간은 학습된 모델의 피험자 점수를 복원 추출한 백분위 부트스트랩이며, 새 코호트에서의 재학습 변동을 포함하지 않는다.

CPU의 1개 스레드와 배치 1에서 준비된 메모리 버퍼를 입력으로 필터, 특징, 정규화 및 순전파를 측정하였다. 최종 MLP는 10개 폴드별 준비 50회와 계측 240회를 적용했다. 평균, 중앙값, 95 및 99백분위수를 계산하였다. 입력 길이는 참조 가능한 신호의 범위이며 갱신 후보는 100 ms마다 생성되었다. CPU 시간에는 버퍼 복사, 신호 수집, 센서 통신 및 구동기 지연이 포함되지 않는다.

### 5. 상호작용 및 목표 길이

피험자 i, 모델 m, 길이 l의 시드 평균 RMSE를 Y(i,m,l)로 두었다. 피험자 내부의 모델·길이 평균을 각각 제거한 뒤 전체 평균을 다시 더해 식 (1)의 상호작용 잔차를 구했다. 점은 해당 첨자에 걸친 평균이다.

R(i,m,l) = Y(i,m,l) − Y(i,m,·) − Y(i,·,l) + Y(i,·,·)　　　　　　　　　(1)

상호작용 크기는 피험자 평균 잔차를 72개 셀에 걸쳐 제곱평균제곱근으로 계산하였다. 10명 벡터의 2¹⁰가지 부호 조합을 열거해 합산 잔차의 제곱합을 비교했다. 귀무하 결합 부호 대칭이 성립해야 계산 p값을 정확 검정으로 해석할 수 있다. 폴드 학습 집합이 6–7명 중복되므로 모집단 수준의 정확성은 확립되지 않는다[17]. 허용오차 목표별 첫 달성은 실제 시험한 길이에서만 판정하였다.

## Ⅳ. 실험 결과

### 1. 구조별 길이 효과 및 목표 달성

공통 입력 72개 셀에서 짧은 길이를 늘리면 대체로 오차가 감소했으며, 600 ms 이후의 변화는 구조에 따라 달랐다(그림 3, 4). 주 분석의 상호작용 RMS는 0.475°(95% 구간 0.383–0.610°, 계산 p=0.001953, 2/1,024)였다. 1D CNN 제외 사후 점검의 값은 0.180°(0.159–0.263°, p=0.003906)였다. 1,000 ms 이하로 제한한 값은 0.256°(0.226–0.336°)였다. 한 사람씩 제외한 효과 범위는 0.438–0.511°였다. 효과량은 평균 오차 곡선에서 가산적 모델·길이 효과를 제거한 잔차 크기다.

![그림 3. 신호 참조 길이에 따른 RMSE. / Fig. 3. RMSE by signal duration.](figures/03_rmse_by_history.png)

![그림 4. 신호 참조 길이에 따른 10° 이내 비율. / Fig. 4. Coverage within 10° by signal duration.](figures/04_coverage_by_history.png)

75% 평균 기준의 첫 시험 길이는 MLP와 TCN 400 ms, 1D CNN과 GRU 500 ms, LSTM 600 ms, Transformer 1,500 ms였다. 평균 80%에 도달한 조건은 없었다. 1D CNN의 500 ms에서는 10명 중 5명에서 개인별 75%를 충족하였다. 평균 달성, 개인 다수 달성 및 이후 길이에서도 유지되는 달성 기준은 차이가 있었다(그림 5). 구조×길이 잔차의 분포는 그림 6과 같다.

![그림 5. 허용오차 목표별 첫 시험 길이. / Fig. 5. First tested duration meeting each coverage target.](figures/05_minimum_tested_history.png)

![그림 6. 구조×길이 상호작용 잔차. / Fig. 6. Architecture-by-duration interaction residuals.](figures/06_interaction.png)

### 2. 파라미터와 계산 비용

표 1과 그림 7에서 800 ms 고정 폭 조건은 MLP 7,393개, 1D CNN 925개, LSTM 1,069개, GRU 805개, TCN 2,197개, Transformer 1,597개였다. 약 1만 개 통제에서도 400·800·1,500 ms의 탐색 상호작용 RMS는 0.593°였다. 통제 비교에서 75%에 도달한 모델은 없었다. 고정 폭과 예산 통제는 학습 샘플 수와 시드가 달라 각각의 조건 안에서 해석하였다. 시간 비교는 동일 CPU의 배치 1 계측이지만, 두 비교군의 계측 세션은 분리되었다. 정밀한 시간 배수는 세션 차이의 영향을 받는다.

표 1. 800 ms 신호에서 고정 폭과 약 1만 개 예산의 비교

Table 1. Fixed-width and approximately 10,000-parameter models at 800 ms

| Design | Model | Params | MAE (°) | RMSE (°) | R² | ≤10° (%) | ≤15° (%) | CPU total (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed width | MLP | 7,393 | 6.61 | 8.94 | .875 | 78.3 | 89.7 | .343 |
| Fixed width | 1D CNN | 925 | 7.54 | 10.19 | .841 | 73.3 | 86.2 | .393 |
| Fixed width | LSTM | 1,069 | 6.68 | 9.07 | .870 | 77.5 | 89.0 | .448 |
| Fixed width | GRU | 805 | 6.81 | 9.13 | .870 | 76.9 | 88.8 | .541 |
| Fixed width | TCN | 2,197 | 6.95 | 9.49 | .859 | 76.1 | 88.2 | .495 |
| Fixed width | Transformer | 1,597 | 7.36 | 10.06 | .844 | 74.3 | 86.5 | .450 |
| Matched budget | MLP | 9,983 | 7.51 | 10.22 | .833 | 73.8 | 85.7 | .967 |
| Matched budget | 1D CNN | 9,912 | 7.90 | 10.88 | .820 | 71.8 | 84.8 | 1.092 |
| Matched budget | LSTM | 9,946 | 7.37 | 10.17 | .838 | 74.5 | 85.9 | 1.140 |
| Matched budget | GRU | 10,071 | 7.63 | 10.27 | .836 | 73.0 | 85.9 | 1.623 |
| Matched budget | TCN | 9,802 | 7.92 | 10.89 | .813 | 72.1 | 84.4 | 1.811 |
| Matched budget | Transformer | 10,507 | 8.22 | 10.98 | .814 | 69.8 | 83.6 | 1.250 |

![그림 7. 약 1만 개 파라미터에서 길이별 오차. / Fig. 7. Accuracy by duration under an approximately 10,000-parameter budget.](figures/07_parameter_budget.png)

그림 8은 동일한 고정 폭 패널의 RMSE–CPU 시간 평면에서 점 추정치로 얻은 Pareto 경계를 보여준다. 참조 길이와 파라미터를 추가한 네 목적 Pareto 집계는 보충 결과에 제공한다. 적은 파라미터가 항상 낮은 처리 시간을 의미하지 않았다. 1,000 ms 공통 블록 MLP의 8.76° 및 78.9%는 이미 관측한 격자의 기술 통계이며, 최종 MLP 선택 성능은 별도로 산출하였다.

![그림 8. 오차와 CPU 계산 시간의 Pareto 경계. / Fig. 8. Pareto frontier for estimation error and CPU processing time.](figures/08_pareto.png)

### 3. 내부 검증 선택 MLP

표 2와 그림 9는 내부 검증으로 입력 구성을 선택한 MLP의 시험 결과이다. 10개 폴드에서 공통 블록 5회, 기존 129개 단일창 3회, 과거 연결 2회가 선택되었다. 참조 길이 400, 600, 800, 1,000 ms는 각각 2, 1, 6, 1개 폴드였으며 학습 가능 파라미터 수는 4,321–57,985개였다. 0, 1,360, 2,270 g에서 RMSE는 각각 9.07°, 8.49°, 9.07°였다. 각도층이 증가하면서 RMSE는 6.12°, 9.71°, 11.99°였으며 10° 이내 비율은 91.5%, 70.4%, 58.5%였다. 각도층의 분포와 동작 조성이 다르므로 이 차이에서 각도 자체의 인과적 효과를 추정하지 않았다.

표 2. 내부 검증 선택 MLP의 제외 피험자 성능

Table 2. Held-out participant performance of the internally selected MLP

| Metric | Mean | SD | Conditional 95% interval |
|---|---:|---:|---:|
| MAE (°) | 6.60 | 1.42 | 5.81–7.47 |
| RMSE (°) | 8.95 | 1.78 | 7.93–10.04 |
| R² | .876 | .047 | .846–.902 |
| Pearson r | .944 | .024 | .929–.957 |
| Within 5° (%) | 53.0 | 9.8 | 47.0–58.3 |
| Within 10° (%) | 78.2 | 7.5 | 73.7–82.6 |
| Within 15° (%) | 89.8 | 4.8 | 86.8–92.5 |
| Within 20° (%) | 95.3 | 3.1 | 93.3–97.0 |

![그림 9. 내부 검증 선택 MLP의 피험자별 성능. / Fig. 9. Accuracy by held-out participant.](figures/09_final_participants.png)

표 3. 내부 검증 선택 MLP의 준비 버퍼 기준 CPU 단계별 시간

Table 3. CPU times from a prepared raw buffer for the selected MLP

| Stage | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) |
|---|---:|---:|---:|---:|
| Preprocessing | .264 | .253 | .339 | .495 |
| Feature extraction | .482 | .298 | 1.565 | 1.793 |
| Normalization | .009 | .008 | .018 | .027 |
| Model forward pass | .064 | .057 | .109 | .156 |
| Total processing | .819 | .734 | 1.983 | 2.301 |

### 4. 입력 표현, 장시간 CNN 및 재구현 대조

같은 800 ms, 같은 57,985개 파라미터에서 특징차와 단순 연결의 RMSE 차이는 −0.15°(95% 구간 −0.55°–0.25°, 연구군 내 Holm p=1.000)였다. 특징차의 개선을 뒷받침할 증거가 충분하지 않았으며 동등성은 평가하지 않았다. 2,000 ms 1D CNN에서 읽기 연산을 최근 다섯 블록 평균으로 바꾸었을 때, 같은 925개에서 RMSE가 12.44°에서 10.02°로 낮아졌다. 동일 개입의 500 ms 결과는 9.50°에서 9.95°로 바뀌었다.

기존 시간 문맥 구현은 각도 범위에 해당하는 끝점부터 선별한 후 이전 행을 찾았다. 연속 필터 상태를 고정한 진단에서 참값 기반 과거 창 선택은 RMSE를 8.69°에서 8.02°로 낮췄다(차이 −0.67°, 조건부 95% 구간 −0.96°–−0.36°, Holm p=0.0625). 그림 10은 이 진단과 버퍼별 필터 초기화 조건을 보여준다. 이전 7.53° 및 83.5%는 동일한 추론 정보 조건에서 산출된 대표 성능으로 사용할 수 없다.

![그림 10. 과거 창 선택 규칙과 필터 상태의 진단 비교. / Fig. 10. Diagnostic comparison of window selection and filter state.](figures/10_leakage_controls.png)

Ruelas-Estrada 등[12]의 CNN–LSTM을 바탕으로 무부하·0–120°·600/40 ms 설정을 구성하고 피험자 분리 조건에서 시험했다. 순서 있는 원시 입력에서 공통 대역통과와 Ruelas 계열 전처리를 쓴 CNN–LSTM RMSE는 각각 11.76°와 23.36°였다. 공통 블록 특징으로 맞추면 CNN–LSTM 및 MLP에서 각각 10.58°와 10.57°였다. 원 논문의 오차 단위 및 분할 배타성이 확인되지 않아 원문 점수와 직접 비교할 수 없다. 시차, 필터 및 원시 표현 변경은 설명용 대조이며 그 결과를 기본 0–90° 성능에 합산하지 않았다.

## Ⅴ. 논의

전체 6×12 교차에서 입력 길이의 효과는 구조마다 달랐다. 평균 상호작용 0.475°는 작은 각도 편차이지만 동일한 점수 기준을 적용했을 때 첫 도달 길이의 차이가 관측되었다. 1D CNN을 제외해도 패턴은 남았으며 크기는 줄었다. 이 연구의 CNN은 전 구간 평균을 사용한다. 긴 버퍼에서 오래된 블록이 읽기에 포함되는 방식이 성능에 영향을 미칠 수 있으며, 최근 블록 읽기의 개선이 이를 뒷받침한다. 다만 500 ms에서는 같은 변경 후 오차가 증가했고, 움직임 속도와 각도 및 부하의 조성도 달랐다. 결과는 이 구현의 특징과 읽기 방식에 한정된다.

MLP는 비교적 짧은 순전파 시간을 보였고, 피험자별 내부 검증에 의해 서로 다른 표현과 길이가 선택되었다. 긴 129개 특징 문맥의 경우 CPU 전체 시간은 순전파보다 특징 계산의 영향을 크게 받았다. 짧은 순전파나 명목 100 ms 갱신 간격만으로 기기의 실제 반응 지연을 판단할 수 없다. 특징차와 단순 연결은 정보량이 같으며 동일 범위와 파라미터에서 성능 효과의 방향과 크기는 불확실하다. 같은 부하와 기록을 사용하는 CNN–LSTM의 결과 역시 전처리와 표현 구성에 의존하였다.

본 연구의 기여는 2채널 sEMG, 공통 끝점과 피험자 배제 조건에서 모델별 길이 효과와 사용 목표, 복잡도 및 비용을 수치로 연결한 데 있다. Zhou 등[8]의 가변 길이·구조 비교와 Lin 등[4]의 일반화·계산 비교는 이 연구와 관련된 선행이다. 75% 및 10°는 비교를 위한 기준이며 임상적으로 검증된 한계값이 아니다. 연구 결과의 참조 범위는 Toro 피험자 10명, 창 격자, 각도와 부하 및 학습 설정에 한정된다. 피험자별 폴드는 학습 자료를 공유하고, 이 코호트는 후보 설계 전에도 분석한 자료다. 공통 시간영역 특징이 일부 구조의 장점을 제한했을 수 있다. 같은 격자에서 모든 구조에 원시 파형을 넣는 실험, 독립 코호트에서의 재현, 센서 통신과 구동기의 실측은 수행되지 않았다. 각도 범위 밖에도 출력을 만들었으나 해당 범위의 성능은 주 연구 질문에 포함되지 않았다.

## Ⅵ. 결론

10명의 2채널 sEMG를 이용한 팔꿈치 각도 추정에서 입력 길이가 오차에 미치는 효과는 신경망 구조에 따라 달랐다. 10° 이내 평균 75%의 첫 시험 길이는 400–1,500 ms였다. 폴드 내부에서 구성과 길이를 선택한 MLP는 RMSE 8.95°와 10° 이내 78.2%를 보였다. 참값 독립 입력 생성, 목표별 첫 시험 길이 및 CPU 단계별 시간을 함께 평가함으로써 이 데이터와 구현에서 정확도와 사용 비용을 비교할 수 있었다.

### 자료 및 연구 수행

자료는 Zenodo의 Toro 공개 자료[13]를 2차 분석했다. 새로운 피험자 모집 또는 신호 취득은 수행하지 않았다. 계산 및 평가 스크립트, 선택 규칙, 결과표와 벡터 그림을 재현 기록에 정리하였다.

### 생성형 AI 활용 공개

OpenAI Codex를 문헌 확인 보조, 분석·검증 코드 작성, 결과 도표 제작, 원고 초안 작성 및 한영 초록 편집에 사용하였다.

## References

[1] Toro-Ossaba A, Tejada JC, Rúa S, Núñez JD, Peña A. Myoelectric model reference adaptive control with adaptive Kalman filter for a soft elbow exoskeleton. Control Eng Pract. 2024;142:105774. https://doi.org/10.1016/j.conengprac.2023.105774

[2] Davarinia F, Maleki A. Comparing the efficiency of recurrent neural networks to EMG-based continuous estimation of the elbow angle. Neural Comput Appl. 2024;36:18515–18530. https://doi.org/10.1007/s00521-024-10175-5

[3] Li H, Guo S, Bu D, Wang H. A two-stage GA-based sEMG feature selection method for user-independent continuous estimation of elbow angles. IEEE Trans Instrum Meas. 2023;72:6502909. https://doi.org/10.1109/TIM.2023.3276522

[4] Lin C, Zhao C, Li N, Dai M. A linear-attention based network for estimating continuous upper limb movement from surface electromyography. Sci Rep. 2026;16:1100. https://doi.org/10.1038/s41598-025-30665-3

[5] Triwiyanto, Wahyunggoro O, Nugroho HA, Herianto. Performance analysis of the windowing technique on elbow joint angle estimation using electromyography signal. J Phys Conf Ser. 2018;1108:012004. https://doi.org/10.1088/1742-6596/1108/1/012004

[6] Triwiyanto, Wahyunggoro O, Nugroho HA, Herianto. Effect of window length on performance of the elbow-joint angle prediction based on electromyography. J Phys Conf Ser. 2017;853:012014. https://doi.org/10.1088/1742-6596/853/1/012014

[7] Xiao F, Wang Y, Gao Y, Zhu Y, Zhao J. Continuous estimation of joint angle from electromyography using multiple time-delayed features and random forests. Biomed Signal Process Control. 2018;39:303–311. https://doi.org/10.1016/j.bspc.2017.08.015

[8] Zhou Y, Liang J, Lu Y, Zhang L, Zhang B, Zhao X. Continuous estimation algorithm of elbow joint angle based on Mamba model. Lecture Notes in Computer Science. 2026;16076:599–610. https://doi.org/10.1007/978-981-95-2101-2_49

[9] Gao Y, Luo Y, Zhao J, Li Q. sEMG-angle estimation using feature engineering techniques for least square support vector machine. Technol Health Care. 2019;27(Suppl 1):31–46. https://doi.org/10.3233/THC-199005

[10] Liu X, Wang J, Liang T, Lou C, Wang H, Liu X. SE-TCN network for continuous estimation of upper limb joint angles. Math Biosci Eng. 2023;20(2):3237–3260. https://doi.org/10.3934/mbe.2023152

[11] Han X, Chen H, Cheng X, Zhao P. Continuous estimation of sEMG-based upper-limb joint angles in the time–frequency domain using a scale temporal–channel cross-encoder. Actuators. 2025;14(8):378. https://doi.org/10.3390/act14080378

[12] Ruelas-Estrada EA, Guzmán-García J, Figueroa-Gil LE, Romero-Andrade JA, León-Salguero EU. A deep learning approach for surface electromyographic signal analysis: toward robotic elbow orthosis control. REMUS. 2025;(14):36–48. https://doi.org/10.59420/remus.2.2025.323

[13] Toro-Ossaba A, Tejada JC. EMG elbow dataset [Internet]. Zenodo; 2023 [cited 2026 Dec 4]. https://doi.org/10.5281/zenodo.7946782

[14] Cho K, van Merriënboer B, Gülçehre Ç, Bahdanau D, Bougares F, Schwenk H, Bengio Y. Learning phrase representations using RNN encoder–decoder for statistical machine translation. Proc EMNLP. 2014:1724–1734. https://doi.org/10.3115/v1/D14-1179

[15] Bai S, Kolter JZ, Koltun V. An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. arXiv [Preprint]. 2018. https://doi.org/10.48550/arXiv.1803.01271

[16] Vaswani A, Shazeer N, Parmar N, Uszkoreit J, Jones L, Gomez AN, Kaiser Ł, Polosukhin I. Attention is all you need. Adv Neural Inf Process Syst. 2017;30. https://papers.nips.cc/paper/7181-attention-is-all-you-need

[17] Bengio Y, Grandvalet Y. No unbiased estimator of the variance of k-fold cross-validation. J Mach Learn Res. 2004;5:1089–1105. https://www.jmlr.org/papers/v5/grandvalet04a.html
