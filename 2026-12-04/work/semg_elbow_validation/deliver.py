"""Write the Korean submission-readiness documents from verified artifacts."""
import json
from pathlib import Path
import pandas as pd
from design import OUT,BASE,FAMILIES

LABELS=dict(zip(FAMILIES,("MLP","1D CNN","LSTM","GRU","TCN","Transformer")))

def num(v,n=2):
    return f"{v:.{n}f}" if pd.notna(v) else "—"

def pc(v):
    return f"{v:.1%}" if pd.notna(v) else "—"

def ms(v):
    return str(int(v)) if pd.notna(v) else "미달"

def table(head,rows):
    return "\n".join("| "+" | ".join(map(str,line))+" |" for line in (head,["---"]*len(head),*rows))

def write(name,*pieces):
    (OUT/(name+".md")).write_text("\n\n".join(pieces)+"\n",encoding="utf-8")

def check_stage(s):
    if len(s)==0 or not (s.fits==20).all():
        raise ValueError("Incomplete report inputs")
    return s

def main():
    d=pd.read_csv(OUT/"controlled_summary.csv")
    t=pd.read_csv(OUT/"controlled_cpu_timings.csv")
    rows=d.merge(t[["study","name","forward_p50_ms","total_p50_ms","total_p95_ms"]],on=["study","name"],how="left",validate="one_to_one")
    cmp=pd.read_csv(OUT/"paired_controls.csv")
    old=pd.read_csv(BASE/"tables"/"main_comparison.csv")
    f=check_stage(rows.query("study=='features'")).set_index("name")
    r=check_stage(rows.query("study=='ruelas'")).set_index("name")
    c=check_stage(rows.query("study=='cnn'")).set_index("name")
    b=check_stage(rows.query("study=='budget'"))
    goals=pd.read_csv(OUT/"threshold_sensitivity.csv")
    wanted=goals.query("metric=='within10' and target==.75")
    reg=pd.read_csv(OUT/"validation_roster_control.csv")
    score_rule=pd.read_csv(OUT/"legacy_scoring_rules_control.csv").groupby("rule").rmse.mean()
    occlusion=pd.read_csv(OUT/"cnn_frozen_occlusion.csv").groupby("mask").rmse.mean()
    raw_clock=pd.read_csv(OUT/"ruelas_frozen_filter_clock.csv").groupby("variant").rmse.mean()
    speed=pd.read_csv(OUT/"cnn_original_speed_strata.csv").groupby(["ms","velocity_quartile"]).rmse.mean().unstack(0)
    stat=json.loads((OUT/"interaction_audit.json").read_text())
    fh=lambda k: f.loc[k,"rmse"]
    bh=lambda k: r.loc[k,"rmse"]
    pair=lambda group,k: cmp[(cmp.study==group)&(cmp.contrast==k)].iloc[0]
    def delta(g,k):
        x=pair(g,k)
        return f"{x.delta_rmse_deg:+.2f}° (95% 구간 {x.ci_low:+.2f}~{x.ci_high:+.2f}°, Holm p={x.p_holm_within_study:.4f})"
    names={
       "block_small_800":"공통 블록·약 9천 개·800 ms","block_large_800":"공통 블록·약 5.8만 개·800 ms",
       "block_small_1000":"공통 블록·약 9천 개·1,000 ms","legacy_full_small":"129개 특징·약 9천 개·800 ms",
       "legacy_full":"129개 특징·약 5.8만 개·800 ms","legacy_current600":"현재 600 ms 특징",
       "legacy_concat":"이전 특징 연결","legacy_delta":"이전 특징의 변화량","legacy_joint":"현재·이전 특징과 변화량",
       "legacy_delta_no_amplitude":"변화량 MLP에서 진폭 마스크","legacy_delta_no_frequency":"변화량 MLP에서 주파수 마스크",
       "legacy_delta_no_thirds":"변화량 MLP에서 하위 구간 마스크","legacy_delta_legacy_recipe":"변화량 MLP에 이전 학습 설정 묶음",
       "legacy_delta_wider_first":"변화량 MLP의 첫 층 확대·둘째 층 축소","legacy_delta_zero_init":"변화량 MLP의 영 상태 초기화",
       "legacy_delta_continuous_filter":"변화량 MLP에 연속 필터 상태",
       "legacy_delta_angle_selected_history":"연속 필터에서 정답 기반 과거 창 선택"}
    feature_table=table(("조건","참조 길이 (ms)","파라미터","MAE (°)","RMSE (°)","10° 이내","순전파 중앙값 (ms)","총 처리 중앙값 (ms)"),
        [(names[i],int(z.ms),int(z["count"]),num(z.mae),num(z.rmse),pc(z.within10),num(z.forward_p50_ms,3),num(z.total_p50_ms,3)) for i,z in f.iterrows()])
    write("FEATURE_ABLATION_KO","# 기존 고성능 MLP의 조건 차이와 제거·교체 실험",
        "기존 KCI 초안의 RMSE 7.53°와 이전 공통 특징 MLP의 8.76°에는 후보 길이, 특징, 학습 크기와 조기 종료, 필터 상태, 정답 보간·출력 범위 제한, 검증 피험자와 과거 창 선택 방식이 함께 반영돼 있다. "
        "따라서 두 수치의 1.23° 차이로 개별 원인을 정하지 않는다. 아래 표는 같은 11,070개 끝점, 새 피험자 LOSO, 두 고정 시드로 다시 맞춘 대조다. "
        "기존 저장 가중치와 예측이 이 조건에서 일치한 세 경우는 두 시드씩 재사용했다. 역사적 방식 재검증과 본 실험은 별도 조건이다.",
        feature_table,
        f"800 ms, 약 9천 파라미터에서 전통 단일창 129개 특징 − 공통 블록 특징의 차이는 {delta('features','feature_family_small_800')}였다. "
        f"약 5.8만 개에서는 {delta('features','feature_family_large_800')}였다. "
        f"129개 특징을 고정하고 크기를 늘린 차이는 {delta('features','size_legacy')}였다. 이 자료에서는 기존 특징군이나 모델 규모가 커지면 항상 좋아진다는 결과가 나오지 않았다.",
        f"동일 800 ms와 동일 57,985개에서 특징차 − 단순 연결 차이는 {delta('features','context_concat')}였다. "
        "연결과 차이는 같은 정보의 가역 표현이다. 현재·이전 값에 차이를 함께 추가한 조건은 비슷한 파라미터로 재조정했으므로 은닉 폭도 달라진다. "
        f"그 조건 − 특징차는 {delta('features','context_joint')}였다. 현재창만 쓰는 600 ms 조건과 전체 길이를 맞춘 800 ms 단일창 조건을 각각 제공했다. "
        "비유의 결과는 동등성 검정을 대체하지 않는다.",
        f"열 수를 유지한 채 진폭·주파수·하위 세 구간 특징을 마스킹한 차이는 각각 "
        f"{delta('features','amplitude')}, {delta('features','frequency')}, {delta('features','subwindows')}였다. "
        "마스킹은 선언된 파라미터 수를 유지하되 실제 사용할 수 있는 입력 정보와 일부 가중치의 유효 자유도를 줄인다.",
        f"연속 필터를 고정한 뒤 과거 창을 정답으로 먼저 선별하면 RMSE가 {fh('legacy_delta_continuous_filter'):.2f}°에서 "
        f"{fh('legacy_delta_angle_selected_history'):.2f}°로 내려갔다. 대응 변화는 {delta('features','retrospective_legacy_selector')}였다. "
        "이 대조에는 배포 시 알 수 없는 과거 정답이 쓰였으므로 역사적 평가의 실시간 타당성을 확인하는 민감도 분석으로만 사용한다. "
        f"이전 학습 설정 묶음의 변화는 {delta('features','fit_recipe')}였다. 학습률·배치·손실 β·감쇠·인내를 함께 바꿨고 최대 120 epoch를 사용했으므로 각각의 기여는 분리하지 않았다.",
        f"숫자순과 이전 문자열순의 검증 피험자가 다른 세 시험 폴드만 다시 학습했다. 두 시드 6회에서 평균 RMSE 차이(이전 검증 피험자 − 신규)는 "
        f"{(reg.rmse_legacy_val-reg.rmse_new_val).mean():+.2f}°였다. 공통점에서 평가 규칙만 바꾸면 "
        f"샘플 끝 레이블 {score_rule.exact_end:.3f}°, 이전 보간 레이블 {score_rule.interpolated_target:.3f}°, "
        f"출력을 범위에 제한한 경우 {score_rule.clipped_prediction:.3f}°였다. 이 값들은 평가 시점이 달라진 전부의 효과를 추정하지 않는다.",
        "동일 CPU의 총 처리는 현재 고정 버퍼 구현에서 계측했다. 이전 발표의 0.63 ms는 129개 특징 한 창과 캐시 문맥의 조합, 순전파의 측정에 근거했다. "
        "새 특징차 방식은 과거 창의 특징을 다시 계산하고 필터도 타이머에 들어가므로, 0.63 ms와의 차이는 상대 속도를 그대로 표현하지 않는다. "
        "연속 필터와 정답 선별 조건은 순전파만 기재했다.",
        "[전 셀·피험자 점수](controlled_fit_scores.csv) · [대응 대조](paired_controls.csv) · [동일 CPU 측정](controlled_cpu_timings.csv) · [검증 피험자 변경](validation_roster_control.csv) · [채점 규칙 대조](legacy_scoring_rules_control.csv)")
    mids=b[b.ms==800].sort_values(["family","budget"])
    approach=pd.read_csv(OUT/"budget_coarse_thresholds.csv")
    budget_interaction=json.loads((OUT/"matched_budget_interaction.json").read_text())
    repair=json.loads((OUT/"budget_width_repair.json").read_text())
    levels=approach.query("target_within10 == .75").set_index("family")
    old750=wanted[wanted.criterion=="participant_mean"].set_index("model")
    time_table=table(("모델","고정폭 기존 격자의 75% 최소 (ms)","약 1만 개의 400/800/1,500 ms 격자 75% 최소","약 1만 개의 시험 구간 최고 10° 이내"),
      [(LABELS[k],ms(old750.loc[k,"first_tested_ms"]),ms(levels.loc[k,"earliest_tested_ms"]),pc(levels.loc[k,"peak_within10"])) for k in FAMILIES])
    write("PARAMETER_BUDGET_ANALYSIS_KO","# 파라미터 예산을 맞춘 별도 비교",
        "800 ms에서 여섯 모델의 5천·1만·3만·6만·10만 예산을 모두 비교했다. 400과 1,500 ms는 1만 개 예산에서만 추가해 기존의 짧은·중간·긴 구간을 비교했다. "
        "600과 1,000 ms는 기존 격자 및 특징 대조에 보존했다. 42개 모델·길이·예산 셀, 10개 LOSO, 2시드다. "
        "각 예산에 가장 가까운 정수 폭을 선택했고, 입력 길이에 따라 MLP·Transformer의 폭을 다시 선택할 수 있다. "
        "통제 실험에서는 동일하게 학습 분할에서 2,048개 행을 뽑아 최대 12 epoch로 훈련했다. 이전 전체 학습 표의 절대 점수와 바로 합치지 않는다.",
        f"첫 MLP 10만 조건은 폭 검색의 상한으로 실제 75,601개였다. 저장된 20개 fit은 보존하고 비교에서 제외했으며, "
        f"상한을 해결한 폭에서 {repair['actual_count']:,}개로 20회 다시 학습·계측했다. 5천-Transformer에서의 정수 폭 오차도 표에 그대로 기록했다. "
        "[교정 기록](budget_width_repair.json)",
        table(("모델","명목 예산","실제 개수","오차 (%)","800 ms RMSE (°)","10° 이내","CPU 총처리 중앙값 (ms)"),
         [(LABELS[z.family],int(z.budget),int(z["count"]),num(100*(z["count"]-z.budget)/z.budget,2),num(z.rmse),pc(z.within10),num(z.total_p50_ms,3))
           for _,z in mids.iterrows()]),
        time_table,
        f"약 1만 개 조건의 6×3 탐색 상호작용 RMS는 {budget_interaction['effect_deg']:.3f}°였다. "
        f"피험자 벡터 부호를 열거한 계산 p는 {budget_interaction['p_exact_if_joint_sign_symmetry']:.4f}였다. "
        "이는 같은 예산에서도 오차 곡선이 달라지는지를 본 점검이며, 학습 폴드 의존성 및 짧은 학습 예산의 영향을 포함한다.",
        "같은 파라미터 수가 연산량, 수용영역, 학습 가능성 또는 필요한 신호 길이의 동일성을 보장하지 않는다. 장거리 구간의 최소 도달은 이 세 지점에서만 확인할 수 있다. "
        "학습 표본 상한과 짧은 최적화는 통제된 탐색 실험을 위해 모두에게 적용한 선택이다. 각 구조의 최적 학습 설정을 찾는 분석은 별도로 남는다.",
        "[모델별 실제 설정 및 피험자 집계](controlled_summary.csv) · [1만 개 예산의 거친 길이 격자](budget_coarse_thresholds.csv) · "
        "[약 1만 개 조건의 상호작용](matched_budget_interaction.json) · [예산 그래프](figures/03_parameter_budget.pdf)")
    rnames={
       "band20":"20–450 Hz","band15":"15–350 Hz","notch_band15":"노치+15–350 Hz","tkeo_band15":"TKEO+15–350 Hz",
       "notch_tkeo_band15":"노치→TKEO→대역통과","notch_band15_tkeo":"노치→대역통과→TKEO",
       "offline_zero_phase":"버퍼 내 영위상+중앙 TKEO","robust_normalization":"중앙값·IQR 정규화",
       "target_minus40":"학습·검증 정답 −40 ms","target_plus40":"학습·검증 정답 +40 ms"}
    ru=table(("전처리·정렬","RMSE (°)","10° 이내"),
      [(rnames[k],num(v.rmse),pc(v.within10)) for k,v in r.iterrows()])
    cn=table(("CNN 조건","500 ms RMSE (°)","2,000 ms RMSE (°)"),
      [(name,num(c.loc[f"{key}_500","rmse"]),num(c.loc[f"{key}_2000","rmse"])) for key,name in
       (("original","기존"),("late_mean","최근 5개 블록 평균"),("dilated","두 번째 합성곱 팽창"),("causal_padding","왼쪽 패딩"))])
    fixed=table(("모델","피험자 평균 75%","6명 이상 75%","8명 이상 75%","평균 기준 이후 미달 길이"),
       [(LABELS[k],ms(wanted[(wanted.model==k)&(wanted.criterion=="participant_mean")].iloc[0].first_tested_ms),
         ms(wanted[(wanted.model==k)&(wanted.criterion=="majority_at_least_6_of_10")].iloc[0].first_tested_ms),
         ms(wanted[(wanted.model==k)&(wanted.criterion=="at_least_8_of_10")].iloc[0].first_tested_ms),
         str(old750.loc[k,"fails_later_ms"]) if pd.notna(old750.loc[k,"fails_later_ms"]) else "—") for k in FAMILIES])
    resource=pd.read_csv(OUT/"controlled_fit_scores.csv")
    new_count=int(resource.reused_from.isna().sum())
    stored_reuse=int(resource.reused_from.notna().sum())
    write("FINAL_VALIDATION_KO","# sEMG 팔꿈치 연속 각도 추정 최종 검증",
        "2026년 12월 4일. 원시 기록·기존 KCI 초안과 실험 자료를 보존하고 이 폴더에서 검증했다. "
        f"이전 교차 예측 2,160개를 재계산했고, 추가 비교에는 새 학습 {new_count:,}회와 일치 확인 후 재사용한 예측 {stored_reuse}회가 있다. "
        "검증 피험자 순서 변경은 별도의 6회다. 폭 검색 상한에 걸린 초기 MLP 예산의 20회는 보존했으며, 비교에는 검증한 폭으로 다시 실행한 20회를 넣었다. "
        "파라미터·CPU 비교는 고정 폭 기존 연구와 예산 통제 후속 연구를 분리해 제시한다.",
        "## 결론",
        "이번 논문의 기여는 피험자가 학습에서 제외된 2채널 팔꿈치 조건에서, **구조에 따른 오차 곡선·목표별 최소 시험 신호 길이·계산 비용을 한 설계로 제시**한 것이다. "
        "기존 상호작용의 크기는 0.475°이며, CNN 제외 후 0.180°다. 폴드 간 학습 피험자가 겹치므로 이 p값과 구간은 Toro의 저장 예측을 대상으로 하는 통계적 근거로 본다. "
        "기존 연구의 창 길이, 모델 비교, 사용자 독립 추정, 시간 측정은 각각 선행하며 Zhou의 최근 논문은 가변 창과 모델 비교를 한 연구에 함께 포함한다. "
        "[통계 검증](STATISTICAL_VALIDATION_KO.md) · [선행연구](LITERATURE_REVIEW_KO.md) · [신규성](NOVELTY_ANALYSIS_KO.md)",
        "## 최소 길이를 판단하는 기준",
        "아래는 ±10° 이내 성공률 75%의 최초 시험 길이(ms)다. 80%는 기존 공통 비교의 6개 모두 평균 기준 미달이다. "
        "6명·8명 기준은 그 이상의 피험자가 각각 본인의 예측 중 75% 이상을 달성했다는 뜻이다.",
        fixed,
        "4개 허용오차·7개 성공률 및 5개 MAE·5개 RMSE 목표를 이전 저장 예측에서 계산했다. "
        "최소 길이의 부트스트랩 상한 공란은 길이 격자 안에서 미달한 반복이 포함됨을 뜻한다. "
        "도달한 반복만 놓은 조건부 구간과, 미달을 포함한 무조건부 구간·도달 확률을 함께 제공했다. [684개 임계값 대조](threshold_sensitivity.csv)",
        "## 긴 입력의 1D CNN",
        cn,
        f"2,000 ms에서 최근 5개 블록만 풀링하면 기존 대비 {delta('cnn','late_mean_2000')}, "
        f"수용영역을 늘리면 {delta('cnn','dilated_2000')}, 왼쪽 패딩을 쓰면 {delta('cnn','causal_padding_2000')}였다. "
        "모두 925개 파라미터이며, 최근 블록 풀링은 오래된 블록 대부분의 직접 기여를 차단한다. 패딩과 팽창의 효과는 이 구조와 학습 설정의 구현 차이를 설명한다.",
        f"기존 CNN의 500→2,000 ms RMSE 증가는 같은 피험자 내 속도 사분위에서 평균 "
        f"{(speed[2000]-speed[500]).min():.2f}~{(speed[2000]-speed[500]).max():.2f}°였다. "
        f"학습된 2,000 ms CNN에서 가장 오래된 400 ms를 입력 평균으로 치환한 RMSE는 {occlusion.oldest_400:.2f}°, "
        f"최근 400 ms를 치환하면 {occlusion.latest_400:.2f}°, 그대로는 {occlusion.unperturbed:.2f}°였다. "
        "치환은 훈련 밖 입력을 만든 민감도 점검이고, 속도층도 각도·부하 조성을 완전히 통제하지 않는다. "
        "공통 시간영역 특징을 쓴 결과로서 원시 파형 CNN 전반의 일반적 특성으로 확대할 근거는 없다. "
        "[CNN 속도별 점수](cnn_control_speed_strata.csv) · [CNN 대조 벡터 그림](figures/05_cnn_temporal_controls.pdf)",
        "## Ruelas 기반 전처리 대조",
        "같은 CNN–LSTM 3,905개 파라미터, 무부하 0–120°, 약 600 ms, 40 ms 스텝, LOSO, 두 시드의 전처리 구성요소 대조다. "
        "전 조건의 학습 부분집합 2,048개와 최대 12 epoch를 통일했다. 이동 정답을 쓸 수 있게 오른쪽 경계 20행을 공통 제거하고, 시험은 변경하지 않은 실제 끝점 각도로 채점했다.",
        ru,
        f"15–350 Hz 대역에서 노치가 있을 때 TKEO를 추가한 차이는 {delta('ruelas','tkeo_with_notch')}였고, "
        f"동일 세 연산을 노치→대역통과→TKEO 순서로 바꾼 차이는 {delta('ruelas','processing_order')}였다. "
        "방향이 반복되었으나 연구군 Holm 5% 기준의 단독 확증은 얻지 못했다. 노치만 추가하거나 대역만 바꾼 대조의 영향은 작았다.",
        f"기존 native 학습 가중치에만 개입한 별도 비교에서 기준 {raw_clock.native:.2f}°, "
        f"필터 인과성을 유지하고 TKEO 위치만 중앙에 맞추면 {raw_clock.causal_centered_tkeo:.2f}°, "
        f"TKEO 한 샘플 지연을 유지하고 필터만 버퍼 내 영위상으로 바꾸면 {raw_clock.zero_phase_delayed_tkeo:.2f}°였다. "
        "이 둘은 전처리를 바꾼 채 재학습한 점수와 구분한다. 영위상 참조는 버퍼 안으로 한정했으며 버퍼 끝 이후 샘플을 쓰지 않았다. "
        "TKEO 후 신호 분포의 채널별 중앙 절대 크기, 95/99백분위와 영 부근 비율을 별도로 보존했다.",
        "원 Ruelas의 오차 단위, 피험자·기록 분할 단위, 층별 폭 및 정규화 구현을 확인하지 못했다. 이번 결과는 명시한 재구현과 평가 조건의 민감도를 보여준다. "
        "[출판사 원문](https://remus.unison.mx/index.php/remus_unison/article/download/323/334) · [신호 분포](ruelas_signal_distribution.csv) · [전처리 벡터 그림](figures/06_ruelas_processing.pdf)",
        "## 검증 자료",
        "[특징 대조](FEATURE_ABLATION_KO.md) · [예산 대조](PARAMETER_BUDGET_ANALYSIS_KO.md) · [심사자 검토](REVIEWER_CRITIQUE_KO.md) · "
        "[교수님 보고용](PROFESSOR_BRIEFING_KO.md) · [검증 JSON](validation_delivery.json)",
        "코드 경로는 `work/semg_elbow_validation`이다. 데이터 준비 `prepare_inputs.py`, 기존 예측 검산 `audit_existing.py`, "
        "체크포인트 단위 실행·재개 `run_controls.py`, MLP 폭 교정 `budget_correction.py`, 추가 민감도 `diagnostic.py`, 성능 집계 `aggregate.py`, "
        "학습 종료 후 CPU 시간 계측 `measure_controls.py`, 벡터 그래프 `figures.py`, 문서 출력 `deliver.py`, "
        "최종 검증 `verify_delivery.py` 순이다. [실험 설정과 코드 해시](run_manifest.json)")
    write("NOVELTY_ANALYSIS_KO","# 논문의 학술적 차별성",
        "**주장 범위**는 고정된 2채널 sEMG와 공통 평가 시점에서, 모델이 입력 원신호 이력을 사용할 때 새 피험자에서의 정확도 곡선과 비용이 어떻게 달라지는지 정량화한 것이다. "
        "선행 원문은 여러 후보값의 시간, 모델 비교, 피험자 독립 결과를 이미 보여준다. 특히 Zhou의 연구는 sEMG+IMU에서 모델 비교와 가변 창을 함께 다룬다. "
        "최초성이나 모든 모델군에 통용되는 길이 규칙은 입증되지 않았다. [원문 조사](LITERATURE_REVIEW_KO.md)",
        table(("후보","근거와 재현성","활용 및 예상 반론","논문에서의 위치"),[
          ("A. 구조×길이 검증","부호반전 결과 재현. 효과 0.475° 및 1D CNN 제외 0.180°","학습 폴드 중복과 10명 표본. 1D CNN 구현을 바꾸면 효과의 한 부분이 달라짐.","핵심 결과"),
          ("B. 목표별 최소 시험 길이","기존 모든 72개 조건 공통 예측. 평균, 6명, 8명의 기준과 재표집 결과","목표값·격자·피험자에 의존. 75%가 임상 허용 기준이라는 증거는 없음.","핵심 결과"),
          ("C. 길이·정확도·파라미터·비용","기존 고정 폭의 실측과 별도 800 ms 예산 비교","CPU 설정, 전처리, 입력 특징 형태가 바뀌면 시간 순위도 달라질 수 있음.","핵심 결과를 보강"),
          ("D. 새 피험자에서의 신호 효율","동일 LOSO와 공통 끝점. 피험자별 성능 분포 제공","외부 코호트·장비·반복 세션 확인 필요.","모든 주장에 적용되는 평가 조건"),
          ("E. 특징과 모델 복잡도의 영향","같은 예산·유효 길이에서의 특징차·연결 대조, 진폭·주파수·하위 구간 제거","정답 기반 선택이 기존 정확도에 영향을 주며, 변환 자체의 우월성은 입증되지 않음.","설명 및 제한 결과"),
        ]),
        "권고 문장. “공개 2채널 자료로 피험자 LOSO를 수행하여, 전체 참조 길이와 구조에 따른 오차 곡선의 차이 및 오차 목표별 관측 최소 길이와 CPU 비용을 비교하였다.” "
        "실행 완결성과 주장 타당성은 [최종 검증](FINAL_VALIDATION_KO.md)과 [통계 검증](STATISTICAL_VALIDATION_KO.md)에 정리했다.")
    write("REVIEWER_CRITIQUE_KO","# 심사자 관점의 검토",
        "투고 전 가장 중요한 수정은 과거 각도 정답으로 문맥을 선별한 결과를 실시간·미관측 조건의 대표 성능으로 사용하지 않는 것이다. 아래 표에서 치명적 문제는 해당 표현을 그대로 쓰면 논문의 중심 주장이 지지되지 않는 경우다.",
        table(("질문","판정","현재 답과 원고에 남길 범위"),[
           ("1. 피험자 10명으로 일반 결론이 가능한가","한계","모델 및 길이 격자에서 일관성은 관측됐다. 독립 코호트 전체로 일반화하지 않는다."),
           ("2. 고정 폭·설정이 공정한가","보완 완료","공통 입력·분할을 통일했고 파라미터 예산 기준을 별도 비교했다. 최적 하이퍼파라미터 경쟁 순위로 해석하지 않는다."),
           ("3. 공통 특징이 구조에 유불리를 만드는가","한계","같은 입력이어서 비교는 가능하나 원시 파형에서 얻을 수 있는 정보를 줄인다. 약 9천 예산에서 특징군에 따라 오차가 달랐다."),
           ("4. 원시 파형에서도 같은가","미확증·한계","원시 파형 CNN–LSTM 600 ms의 전처리는 검증했다. 여섯 구조의 원시 파형×복수 길이 실험은 수행하지 않았다."),
           ("5. 75% 기준은 적절한가","보완 완료","비교용 탐색 기준이다. 4개 각도 기준, 7개 목표 확률 및 절대 오차 목표를 모두 민감도 표에 실었다."),
           ("6. 1초 초과가 왜 필요한가","보완 완료","오차 포화와 저하를 구분하는 대조다. 공인된 1초 경계는 찾지 못했다."),
           ("7. 파라미터와 시간이 비교 가능한가","범위 제한","같은 CPU, 스레드, 배치에서 실제 파라미터와 타이머 범위를 기록했다. 센서 또는 장치 구동 지연에는 적용하지 않는다."),
           ("8. 미래나 정답이 쓰였는가","치명적 표현 수정","주 조건의 고정 버퍼 이후 샘플은 차단했다. 역사적 정답 기반 과거 창 선별 및 버퍼 내 영위상 대조는 별도로 표시한다."),
           ("9. 기존 MLP와 새 결과 차이는 무엇인가","보완 완료","특징·예산·설정·필터·문맥·검증 순서를 대조했다. 이전 7.53°의 실시간 우위나 하나의 단일 원인은 확정할 수 없다."),
           ("10. 타 데이터에서 재현되는가","한계","Toro 밖에서 신규 피험자·장비·세션을 검증하지 않았다."),
           ("11. 새 지식이 있는가","주장 한정","동일 2채널 LOSO에서 전체 길이×구조, 대응 오차, 목표 및 CPU 사이의 관계를 평가했다. Zhou의 가변 창·모델 비교를 함께 인용한다."),
           ("12. 통계적 차이가 실용적인가","한계","상호작용 크기·절대 오차와 부트스트랩 구간을 함께 보고한다. 임상적 최소 중요 차이, 동등성 또는 장치 효용은 별도 검증이 필요하다.")
        ]),
        "공유 학습 데이터의 영향을 따로 떼어 낸 타당한 일반화 검정은 현재 표본에서 확보하지 못했다. 정확 열거를 모집단 확증으로 표기하거나 공개 Toro 데이터의 반복 사용을 외부 검증으로 서술하면 치명적이다. "
        "사전 등록된 외부 검증 없이 논문은 동일 데이터셋 벤치마크로 제출할 수 있다. [통계 검정과 영향 분석](STATISTICAL_VALIDATION_KO.md)")
    orig=pd.read_csv(BASE/"tables"/"main_comparison.csv").query("ms == 800").set_index("family")
    reasons={"mlp":"완전연결 기준선","cnn1d":"국소 시간 합성곱","lstm":"셀 상태와 게이트 순환","gru":"간소화된 게이트 순환","tcn":"팽창 인과 합성곱","transformer":"위치 정보를 포함한 전역 attention"}
    model_brief=table(("모델","선정 이유","800 ms 파라미터","800 ms RMSE","CPU 중앙값","75% 최초 시험 길이"),
        [(LABELS[k],reasons[k],int(orig.loc[k,"trainable_parameters"]),num(orig.loc[k,"rmse"]),
          num(orig.loc[k,"processing_median_ms"],3),ms(old750.loc[k,"first_tested_ms"])) for k in FAMILIES])
    window=(OUT/"WINDOW_SELECTION_KO.md").read_text(encoding="utf-8")
    window_table="\n".join(l for l in window.splitlines() if l.startswith("|"))
    write("PROFESSOR_BRIEFING_KO","# 교수님 보고용 연구 결과",
        "**논문의 중심 질문**은 처음 보는 피험자에서 오차 목표를 맞추는 데 구조별로 얼마나 긴 2채널 근전도 이력이 필요하며, 그때 CPU 비용이 얼마인지다. "
        f"기존 72개 셀을 재검산한 상호작용은 {stat['all_6']['effect_deg']:.3f}°이며, 1D CNN 제외 시 {stat['excluding_cnn_posthoc']['effect_deg']:.3f}°다. "
        "새 피험자 예측은 분리했지만 학습 폴드가 겹치므로 검정을 외부 코호트의 확증으로 제시하지 않겠다.",
        "## 여섯 구조의 선정과 기존 고정 폭 결과",model_brief,
        "표의 첫 길이는 피험자 평균 절대오차 10° 이내 75%를 달성한 최초 시험 지점이다. 실측은 원시 버퍼 준비 이후 CPU 배치 1이며, 공식 정확도 기준이 아니다. "
        "파라미터에 따른 영향을 별도로 검토하기 위해 800 ms에서 다섯 예산을 모두 측정하고, 약 1만 개 조건에서 400/800/1,500 ms를 비교했다. [예산별 결과](PARAMETER_BUDGET_ANALYSIS_KO.md)",
        "## 12개 입력 시간의 선정",window_table,
        "## 선행연구와 차이 및 보완 결과",
        "Triwiyanto는 창 길이를, Lin은 새 피험자와 모델별 장치 시간을, Li는 사용자 독립 피험자의 특징 선택을 분석했다. "
        "Zhou는 IMU를 함께 사용하며 모델 비교와 가변 창 실험을 포함했다. 이번 연구는 공통 2채널 sEMG와 고정된 검증 조건에서 모델×길이 완전 교차, 대응 오차, 목표별 최초 시험 길이와 CPU를 함께 제시한다. [원문 비교](LITERATURE_REVIEW_KO.md)",
        f"동일 800 ms에서 특징차와 단순 연결의 차이는 {delta('features','context_concat')}였다. "
        "기존 7.53°에는 정답에 따라 과거 창이 달라지는 평가 절차가 있었고, 이를 제거한 조건을 주 결과로 제시한다. "
        f"2,000 ms의 1D CNN은 최근 풀링으로 {c.loc['original_2000','rmse']:.2f}°에서 {c.loc['late_mean_2000','rmse']:.2f}°가 되었다. "
        "따라서 긴 입력의 악화는 이번 풀링·수용영역 구현에 의존하는 부분이 있다. [특징 대조](FEATURE_ABLATION_KO.md) · [최종 검증](FINAL_VALIDATION_KO.md)",
        "사람 10명과 하나의 공개 자료, 고정 또는 제한된 최적화, 공통 특징 표현, 장치 연결을 포함하지 않은 CPU 측정이 결론의 범위다. "
        "같은 조건을 복사한 외부 코호트나 전체 원시 파형 교차의 재현 여부는 보류한다.")

if __name__=="__main__":
    main()


