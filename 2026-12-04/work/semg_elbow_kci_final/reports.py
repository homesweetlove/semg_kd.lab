"""Write the Korean evidence and replication notes from locked output tables."""
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/semg_elbow_kci_final"
VAL=ROOT/"outputs/semg_elbow_validation"
OLD=ROOT/"outputs/semg_elbow_factorial"
LABEL={"mlp":"MLP","cnn1d":"1D CNN","lstm":"LSTM","gru":"GRU","tcn":"TCN","transformer":"Transformer",
       "block":"공통 블록","legacy":"129개 단일창","concatenation":"과거 특징 연결","difference":"과거 특징차"}


def write(name,text):
    (OUT/(name+"_KO.md")).write_text(text.strip()+"\n",encoding="utf-8")


def table(head,rows):
    return "\n".join(["| "+" | ".join(head)+" |","| "+" | ".join(["---"]*len(head))+" |",
                      *["| "+" | ".join(map(str,row))+" |" for row in rows]])


def jsonread(path):
    return json.loads(path.read_text(encoding="utf-8"))


audit=jsonread(OUT/"archived_fit_audit.json")
totals=pd.DataFrame(audit["counts"]).groupby("classification")["count"].sum()
summary=jsonread(OUT/"final_results.json")
pipeline=jsonread(OUT/"pipeline_audit.json")
selected=pd.read_csv(OUT/"nested_selections.csv")
metric=pd.read_csv(OUT/"final_metrics.csv")
by=pd.read_csv(OUT/"final_per_participant.csv").query("category=='overall'")
features=pd.read_csv(OUT/"candidate_test_diagnostics.csv")
timings=pd.read_csv(OUT/"final_timing_summary.csv").query("candidate=='all_folds'")

write("DATA_LEAKAGE_AUDIT",f"""
# 정답 의존 및 평가 분할 감사

2026년 12월 4일 기준. 앞선 4,212회 및 새로 확정한 절차를 대상으로 했다. 학습된 가중치와 기존 원시 자료는 별도 경로에 보존했다.

## 문제 위치와 영향

초안의 시간 문맥 MLP는 Desktop/new/eval_toro_loso_benchmark.py 53행의 `context_features`에서 각도 범위 선별 이후 남은 행을 기준으로 과거 위치를 골랐다. 각도 범위를 벗어난 시점이 제거되면 앞선 행이 실제 직전 갱신 시점과 달라지거나 현재 특징으로 대체되었다. 관절각에 따라 모델 입력이 바뀌었으므로 저장된 RMSE 7.53° 및 10° 이내 83.5%는 추론 가능한 대표 성능에서 제외하였다. 기존 11,067개 평가점 중 1,076개에서 차이가 관측되었다.

연속 필터를 둔 상태에서 과거 선택만 시계 고정에서 참값 기반으로 변경한 통제는 8.69° → 8.02°였다. ΔRMSE −0.67° [−0.96, −0.36], Holm p=0.0625이다. 이는 원인을 확인하는 진단으로 사용한다. 과거 고정 격자 재분석의 단일창 8.36°와 특징차 8.24°(p=.375)는 별도 이전 학습·평가 규칙의 분석이며 새 MLP의 결과에 합산할 수 없다.

## 열 가지 확인 항목

| 항목 | 수정 및 검증 |
|---|---|
| 입력창 생성 | 원시 기록 길이·100 ms 시계에서 먼저 전체 입력을 생성하고 IMU 레이블을 후속 결합했다. 60개 기록의 14,256개 끝점을 모두 포함한다. |
| 과거 입력창 선택 | 현재, 100 ms 전, 200 ms 전의 실제 샘플 위치를 사용한다. 한 관절각에 의해 이전 창이 제거되는 경로를 없앴다. |
| 0–90° 범위 | 닫힌 구간. 학습 목표, 검증 및 사후 채점의 제한이다. 예측은 범위가 알려지지 않아도 14,256개 전체에서 생성된다. |
| 특징 추출 | 8개 공통 블록 특징, 또는 기존 129개 특징은 자료가 아니라 원시 sEMG 버퍼만 받는다. 기존 각도 선별 캐시도 통과한 버퍼 내부에서는 독립적으로 계산되었다. |
| 시간 문맥 | 이전 두 창은 현재 끝점으로부터 역산하고 동일 기록 안에서 완전한 버퍼가 필요하다. 참값이 90°를 넘는 3,186개 시점을 건너뛰지 않는다. |
| 필터 | 주 비교는 동일 버퍼 내 인과 IIR이며 첫 샘플로 초기화한다. 16개 조건에서 끝점 뒤 원시 신호 변경에 불변임을 확인했다. 버퍼 경계 넘김은 16개 조건에서 오류로 확인했다. 연속 상태 진단은 더 오래된 과거 신호를 참조할 수 있다. |
| 정규화 | 폴드 안 학습 8명의 자료에서 평균·표준편차 계산. 저장 입력·통계 재사용분을 다시 대조했다. |
| 자료 분할 | 학습 8명, 검증 1명, 시험 1명은 서로 배타적이다. Ruelas 기록 분할은 피험자 중복을 허용하므로 별도 표시했다. |
| 설정 선택·조기 종료 | 학습 과정의 정지 및 후보 선택에 검증 피험자만 사용한다. 앞선 원시 자료 탐색 이력이 있어 외부 독립 검증으로 해석하지 않는다. |
| 채점 대상·시점 | 기록·표본 인덱스와 참값을 저장, 11,070개 범위 내 끝점에서 주 지표 산출. 범위 밖도 추론을 저장했으나 대표 점수의 분모에서는 제외했다. |

90° 초과 시점 다음에 범위 내로 들어온 538개 전환을 확인했다. 그 중 실측 전환점에서 16개 모든 표현×길이의 미래 불변성과 레이블 후결합 방식의 저장 특징을 확인했다. 재사용 8개 셀의 전체 11,070개 입력은 기존 값과 최대 차이 {pipeline['max_old_feature_difference']:.1f}였다. 기존 교차실험은 끝점 선별 시 참값을 사용했으나, 고정 오프셋과 버퍼별 필터는 선택된 점의 sEMG만으로 독립 계산되었다.

## 기존 결과 분류

{table(["분류","건수","사용 범위"],[(status,int(totals.get(status,0)),description) for status,description in [
("그대로 사용 가능","공통 교차, 고정 격자 문맥, 예산 및 특징·CNN 대조"),
("수정 후 사용 가능","Ruelas식 비교를 별도 패널로 표기, 연속 상태의 참조 범위 설명"),
("재실험 필요","4,212회 내부에서 발견된 재학습 대상 없음"),
("참고용 보존","파일럿, 기록 분리, 검증 피험자 배치 대조"),
("최종 성능 제외","정답 기반 시간 문맥 진단만 허용")]])}

원본 2,766회와 추가 1,446회를 각각 대조했다. 100개 중복 인용과 실제 폭이 잘못되었던 별도 20회는 4,212회에 포함하지 않았다. 후자는 이미 100,129개로 교정된 기록을 집계했다. 오래된 초안 7.53° 실험도 별도 기록이다. 새 학습 240회는 네 참조 길이×네 표현의 내부 선택표에서 저장 가중치가 없었던 8개 셀을 채우는 데만 사용하였다.

[실험별 감사 CSV](archived_fit_classification.csv) · [범주별 집계](archived_fit_classification_counts.csv) · [입력 회귀 검증](pipeline_audit.json) · [새 실험·재사용 구성](selection_protocol.json)
""")

score_names={"mae":"MAE (°)","rmse":"RMSE (°)","r2":"R²","pearson":"Pearson r",
             "within5":"5° 이내 (%)","within10":"10° 이내 (%)","within15":"15° 이내 (%)","within20":"20° 이내 (%)"}
metric_rows=[]
for row in metric.query("category=='overall'").itertuples():
    multiplier=100 if row.metric.startswith("within") else 1
    prec=1 if multiplier==100 else (3 if row.metric in ("r2","pearson") else 2)
    vals=[f"{v*multiplier:.{prec}f}" for v in (row.mean,row.sd,row.ci_low,row.ci_high)]
    metric_rows.append([score_names[row.metric],vals[0],vals[1],f"{vals[2]}–{vals[3]}"])
person_rows=[(r.participant,int(r.rows),f"{r.mae:.2f}",f"{r.rmse:.2f}",f"{r.within10*100:.1f}",
              LABEL[s.feature],s.ms,f"{s.parameters:,}") for r,s in zip(by.itertuples(),selected.itertuples())]
timing_rows=[(r.stage,*[f"{v:.3f}" for v in (r.mean_ms,r.p50_ms,r.p95_ms,r.p99_ms)]) for r in timings.itertuples()]
strata=[]
for (category,level),d in metric.query("category!='overall'").groupby(["category","level"]):
    rm=d.set_index("metric").loc["rmse"]
    coverage=d.set_index("metric").loc["within10"]
    strata.append(("부하 (g)" if category=="load_g" else "각도 (°)",level,rm.rows_per_seed,
                  f"{rm['mean']:.2f} [{rm.ci_low:.2f}–{rm.ci_high:.2f}]",
                  f"{coverage['mean']*100:.1f} [{coverage.ci_low*100:.1f}–{coverage.ci_high*100:.1f}]"))
write("FINAL_MODEL_RESULTS",f"""
# 내부 검증으로 선택한 MLP의 최종 성능

Toro 10명, 3시드, 60개 기록, 11,070개 평가점, 0–90°. 모든 후보는 같은 끝점·부하·시드와 100 ms 갱신의 피험자 분할을 따랐다. 시험 점수 이전에 폴드별 구성과 길이를 동결했다. 아래 값은 제외 피험자별 지표에 동일 가중치를 준 값이다. 파라미터는 4,321–57,985개, 실제 표본수는 410–1,024개(명목 400–1,000 ms)였다. 참조 길이 800 ms가 6개 폴드였으며 특징차는 선택되지 않았다.

{table(["지표","평균","피험자 SD","조건부 95% 구간"],metric_rows)}

## 피험자별 결과

{table(["피험자","끝점","MAE (°)","RMSE (°)","10° 이내 (%)","선택 입력","전체 길이 (ms)","파라미터"],person_rows)}

## 부하별 및 각도별 결과

{table(["구분","범위","끝점","RMSE (°)와 95% 구간","10° 이내 (%)와 95% 구간"],strata)}

모든 층은 10명을 포함한다. 전체 지표의 층별 SD와 95% 구간은 [최종 지표](final_metrics.csv)에 있다. 각도층 경계는 [0,30], (30,60], (60,90]이다.

## 동일 CPU에서 처리 단계별 계측

{table(["단계","평균 (ms)","중앙값 (ms)","P95 (ms)","P99 (ms)"],timing_rows)}

흐름은 준비된 원시 버퍼 → 인과 필터 → 특징 → 정규화·텐서화 → 배치 1 순전파이다. PyTorch CPU 단일 스레드에서 각 외부 폴드의 시드 42에 대해 워밍업 50회 뒤 240회 계측했다. 총 2,400회이다. 중앙값은 단계 합산으로 얻지 않았다. 첫 추론에 필요한 명목 수집 길이와 100 ms 출력 후보 간격은 CPU 처리 시간과 별개이다. 센서 통신과 물리적 동작 반응 시간은 계측 범위 밖이다.

[정책](selection_protocol.json) · [폴드 선택표](nested_selections.csv) · [개별 예측](final_predictions.csv) · [시드별 지표](final_per_seed.csv) · [CPU 계측 상세](final_timing_summary.csv)
""")

six=pd.read_csv(OUT/"six_model_comparison.csv")
comp_rows=[]
for name,key in [("고정 폭","fixed_width"),("약 1만 개","matched_approximately_10000")]:
    for d in six[six.comparison==key].itertuples():
        comp_rows.append((name,LABEL[d.family],d.ms,f"{d.parameters:,}",f"{d.mae:.2f}",f"{d.rmse:.2f}",f"{d.r2:.3f}",
                          f"{d.within10*100:.1f}",f"{d.within15*100:.1f}",f"{d.feature_median_ms:.3f}",
                          f"{d.forward_median_ms:.3f}",f"{d.processing_median_ms:.3f}"))
feature_rows=[(LABEL[r.feature],r.ms,r.base_ms,f"{r.parameters:,}",f"{r.mae:.2f}",f"{r.rmse:.2f}",
               f"{r.rmse_sd:.2f}",f"{r.within10*100:.1f}") for r in features.itertuples()]
grid=pd.read_csv(VAL/"threshold_sensitivity.csv").query("metric=='within10' and criterion=='participant_mean'")
grid_rows=[]
for family,group in grid.groupby("model"):
    def earliest(t):
        r=group[group.target==t].iloc[0]
        answer=str(int(r.first_tested_ms)) if pd.notna(r.first_tested_ms) else "미달"
        return f"{answer} ({r.bootstrap_attainment:.1%})"
    grid_rows.append([LABEL[family],*[earliest(t) for t in (.70,.75,.80,.85,.90)]])
write("FINAL_COMPARISON",f"""
# 구조·입력 길이 및 문헌 비교

## 800 ms 동일 길이에서의 6개 구조

{table(["설계","모델","전체 (ms)","파라미터","MAE (°)","RMSE (°)","R²","≤10° (%)","≤15° (%)","특징 (ms)","순전파 (ms)","전체 (ms)"],comp_rows)}

피험자 10명, 고정 폭 3시드 및 통제 2시드. 시간은 배치 1, CPU 1스레드의 준비 버퍼 이후 중앙값. 두 패널의 학습 자원 및 계측 세션이 다르므로 패널 간 비용 배수 비교는 제한적이다. 예산 통제에서는 400·800·1,500 ms에서 75% 달성 조건이 없었고 6×3 상호작용 RMS는 0.593°였다.

## 최종 후보 16개 구성의 시험 점수

{table(["입력","전체 (ms)","기본창 (ms)","파라미터","MAE (°)","RMSE (°)","RMSE SD (°)","≤10° (%)"],feature_rows)}

내부 선택표를 확정한 뒤 같은 시험 폴드·3시드로 계산한 기술 통계이다. 이 표의 최저값은 최종 절차의 점수를 대체하지 않는다. 같은 800 ms와 57,985개의 특징차−단순 연결 ΔRMSE −0.15° [−0.55, +0.25], Holm p=1.000.

## 목표별 최초 시험 길이

{table(["구조","70%","75%","80%","85%","90%"],grid_rows)}

각 칸은 ms와 10명 재표집에서 해당 격자 내에 한 번이라도 목표를 충족한 비율이다. 피험자 평균 기준이며 추정된 생리적 최소값이 아니다. MAE, RMSE, 5°·15°·20° 기준 및 개인 다수 달성은 [별도 민감도 표](../semg_elbow_validation/threshold_sensitivity.csv)에 있다.

## 선행연구 비교

{(VAL/'LITERATURE_REVIEW_KO.md').read_text(encoding='utf-8').split(chr(10),1)[1]}

## 비교표와 실험 기록

[72개 셀 수치](factorial_72_cells.csv) · [6개 모델 단계별 CPU](six_model_comparison.csv) · [4목적 Pareto](../semg_elbow_factorial/tables/pareto.csv) · [교차·길이·1,000 ms 민감도](../semg_elbow_validation/interaction_audit.json) · [모델별 원 설계와 sEMG 근거](../semg_elbow_validation/MODEL_SELECTION_KO.md)
""")

write("FINAL_NOVELTY","""
# 연구 차별성과 근거

1. 2채널 sEMG만 사용한 미학습 피험자 10명의 공통 끝점에서 6개 구조×12개 길이를 비교했다. 상호작용 RMS 0.475° [0.383–0.610]와 계산 p=2/1,024를 얻었다. CNN 제외 0.180°, 1,000 ms 이하 0.256°는 사후 민감도다. 해당 규모는 분명히 보고하고 실제 적용상 허용 기준과 구별한다.
2. 같은 오차 목표에 처음 도달한 시험 길이를 비교했다. 10° 이내 평균 75%의 첫 교차는 400–1,500 ms였다. 80%는 미달했다. 피험자 다수 또는 이후 길이에서도 기준을 유지하도록 요구하면 답이 달라진다.
3. 참조 길이와 CPU 전체 처리, 순전파, 파라미터 수의 관계를 비교했다. 같은 예산과 같은 폭은 별도 실험이며 동일 순위를 요구하지 않는다. 원시 파형을 모든 구조에 교차한 성능은 확인하지 않았다.
4. 독립적인 시계로 역사적 각도 의존을 제거하고 내부 검증에서 선택한 MLP의 성능을 보고했다. 동일 전체 길이와 파라미터 수의 특징차 대조에서는 개선 효과가 확인되지 않았다.

Zhou 등은 모델과 가변 창을 한 연구에서 비교했고 Lin 등은 사람 배제 평가와 실측 계산 비용을 함께 다뤘다. 연구의 차별성은 특정 시간 또는 모델의 최초 사용과 분리하며, 공통 조건에서 구조에 따른 길이 효과와 관측 임계값을 실증한 범위로 서술한다. Xiao와 Zhou의 접근 제한은 선행 비교에 남겼다.

[비교 및 공개 근거](FINAL_COMPARISON_KO.md) · [통계 검증](../semg_elbow_validation/STATISTICAL_VALIDATION_KO.md)
""")

def from_validation(name):
    text=(VAL/(name+".md")).read_text(encoding="utf-8")
    for file in VAL.rglob("*"):
        if file.is_file() and file.parent in (VAL,VAL/"figures"):
            path=file.relative_to(VAL).as_posix()
            text=text.replace(f"]({path})",f"](../semg_elbow_validation/{path})")
    return text


windows=from_validation("WINDOW_SELECTION_KO")
models=from_validation("MODEL_SELECTION_KO")
write("PROFESSOR_BRIEFING",f"""
# 교수님 논의 자료

“이번 연구에서는 동일한 2채널 sEMG와 새 피험자 평가 조건에서, 어떤 구조가 목표 오차에 도달하려면 어느 정도의 신호 이력이 필요한지 비교했습니다. 모델과 길이의 상호작용은 0.475°였고, 10° 이내 평균 75%를 처음 충족한 시험 길이는 400–1,500 ms였습니다. 실제 각도가 과거 창 선택에 들어가는 경로를 제거하고 내부 검증에서 입력을 선택한 결과 RMSE 8.95°, 10° 이내 78.2%였습니다. 동일 길이에서 특징차가 단순 연결보다 낫다는 증거는 충분하지 않았습니다.”

## 피드백별 근거

- 100–2,000 ms 설정은 아래 12개 근거를 참고한다. 1,000 ms를 공인 기준으로 해석할 근거는 확보하지 못했다.
- 여섯 모델은 완전연결, 국소 합성곱, 두 순환 게이트 구조, 팽창 합성곱, 어텐션이라는 서로 다른 시간 처리 방식을 구현한다. 같은 800 ms에서 파라미터·특징·순전파·전체 CPU 시간은 [비교표](FINAL_COMPARISON_KO.md)에 있다.
- Zhou는 길이와 모델의 선행 비교, Lin은 LOSO와 실측 시간 비교, Ruelas는 같은 데이터의 고정 600 ms 선행이다. Ruelas의 수치와 절대 비교할 단위와 분할 정보는 확보하지 못했다.
- 반복 실험의 다음 우선순위는 독립 피험자 코호트와 참조 길이·갱신·센서 이후 지연을 함께 기록할 시험 설계다. 후속 구조 실험은 동일 원시 파형 비교와 공통 설정의 검증 예산을 먼저 맞춘다.

## 12개 입력 시간의 근거

{windows.split(chr(10),1)[1]}

## 모델 선정 근거

{models.split(chr(10),1)[1]}
""")

write("REVIEWER_FINAL_CHECK","""
# 심사자 관점 최종 점검

## 치명적 문제 및 해결 확인

| 점검 | 확인 |
|---|---|
| 배포 당시 얻을 수 없는 각도 기반 과거 선택 | 기존 보고값 제외. 시계가 먼저 생성한 같은 기록의 고정 오프셋과 버퍼 내 인과 필터를 확인했다. |
| 시험 결과로 우승 후보를 확정 | 폴드별 내부 검증 점수와 선택 CSV를 선행 기록하고 시험을 나중에 수행했다. 독립 피험자 코호트의 확증과 구별했다. |
| 서로 다른 논문의 오차 순위 | Ruelas·Xiao에서 단위가 없는 값의 각도 환산 금지. Ruelas 재구현 및 타 관절 연구를 별도 해석했다. |

## 수정 반영 및 제출 전 저자 확인

- 연구 질문은 상호작용 크기, 목표별 시험 최소 길이, CPU와 파라미터로 제한했다. 시간·모델을 비교한 선행을 인용하고 최초성 문구를 제외했다.
- 신호 처리 구조와 공통 평가 조건, 예산 차이, 효과 크기와 p의 가정 및 특징차의 부정적 결과를 모두 원고에 반영했다.
- 학회 공개 지침의 A4, 2.5 cm 여백, 1.5줄, 본문 11 pt, 영문 표·그림 요소와 양국어 제목, 영문 초록·키워드, 연속 면수와 독립 참고문헌 쪽을 적용했다. 기존 게재본 및 초안의 저자·제목 배치를 참고했다. [학회 공식 지침](https://kosombe.or.kr/journal/sub02.html)
- 기존 원고에서 확인된 교신저자 전자우편과 기관 주소를 사용했다. 교신 전화번호, 이해상충·지원금 상태 및 공개 2차 분석의 기관 윤리 적용 여부는 저자의 확인과 선언이 필요하다. 학회 JAMS는 저자점검표, 윤리 준수 서약서, 이해상충 및 해당 시 AI 활용 공개서를 요구한다. 원고에 사용 범위 공개 문단을 넣었다. [학회 JAMS 투고규정](https://kosombe.jams.or.kr/co/com/EgovMenu.kci?s_url=/sj/config/soceHomePgConf/guide/sjGuidEssiontialView.kci?guidDivCd=02&s_MenuId=MENU-000000000011000&s_tabId=1)

## 연구 한계

10명과 공유 LOSO 학습 자료는 모집단 가설 검정의 정확성을 보장하지 않는다. 후보가 이미 탐색한 코호트에서 발전했다. 공통 특징, 모델 폭, 제한된 학습 예산의 결과이므로 개별 모델군의 상한 성능으로 확대할 수 없다. 전체 원시 파형 교차, 독립 외부 재현, 물리적 시스템 지연은 미검증이다. 검색에서 Zhou 전문과 Xiao 세부 표 일부는 확보하지 못했다.

[정답 의존 감사](DATA_LEAKAGE_AUDIT_KO.md) · [최종 검증 기록](verification.json)
""")

write("REPRODUCIBILITY","""
# 재현 및 파일 경로

최종 분석은 `work/semg_elbow_kci_final`의 스크립트를 워크스페이스 루트에서 실행한다. 기존 모형과 데이터는 읽기만 한다. 기존 경로는 `work/semg_elbow_factorial/protocol.py`의 RAW, LEGACY 및 DESKTOP에서 확인할 수 있다. 공개 원자료는 Zenodo 7946782이고 원시 기록 60개의 검증 근거는 기존 `outputs/semg_elbow_factorial/data_audit.json`에 있다.

```powershell
python work/semg_elbow_kci_final/pipeline.py prepare
python work/semg_elbow_kci_final/pipeline.py fit --workers 3
python work/semg_elbow_kci_final/archive_audit.py
python work/semg_elbow_kci_final/results.py
python work/semg_elbow_kci_final/candidate_diagnostic.py
python work/semg_elbow_kci_final/figures.py
python work/semg_elbow_kci_final/reports.py
python work/semg_elbow_kci_final/render_manuscript.py
python work/semg_elbow_kci_final/verify.py
```

준비는 기록별 시계와 신호만으로 16개 후보를 만들고 각도 정보를 나중에 결합한다. 240개 가중치는 이전 체크포인트를 사용한다. 240개 새 체크포인트와 학습 로그는 이 결과 폴더의 `new_fits`에 보존한다. 유효 가중치가 존재하면 재사용한다. 값 비교의 감사 기록과 진단용 표는 재생성할 수 있다.

CPU 표는 계측 시점과 백그라운드 부하에 따라 달라진다. 실제 원고의 시간은 보존한 `final_timing_trials.csv`의 실행에서 나온 값이다. 같은 프로그램을 이용해 다른 시점에 계측할 때 숫자가 달라질 수 있다. 고정 폭/예산 패널은 앞선 별도 계측 세션의 수치를 보존했다. 통계의 재표집 시드는 791이며, 패널별 기존 추정 사양은 선행 결과 폴더에 기록되어 있다.

[최종 결과 JSON](final_results.json) · [계측 환경](final_timing_environment.json) · [입력·시점 검사](pipeline_audit.json) · [최종 검증](verification.json)
""")
