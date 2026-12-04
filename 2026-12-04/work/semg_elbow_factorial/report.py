"""Generate the Korean research report from measured results only."""
import argparse
import json
import platform

import numpy as np
import pandas as pd

from protocol import OUTPUT, STAGES, schedule

LABELS = {"mlp": "MLP", "cnn1d": "1D CNN", "lstm": "LSTM", "gru": "GRU", "tcn": "TCN",
          "transformer": "Transformer", "ruelas": "파형 CNN–LSTM", "context_mlp": "시간 문맥 MLP",
          "cnn_lstm_frames": "공통 특징 CNN–LSTM"}


def number(x, digits=2):
    return f"{x:.{digits}f}" if pd.notna(x) else "—"


def row(values):
    return "| " + " | ".join(map(str, values)) + " |"


def section_table(headings, values):
    return "\n".join([row(headings), row(["---"] * len(headings)), *[row(r) for r in values]])


def completed_counts():
    return {
        stage: [sum(1 for _ in (OUTPUT / stage).glob("*/*/seed_*.json")), len(list(schedule(stage)))]
        for stage in STAGES
    }


def metric_text(r):
    return f"RMSE {r.rmse:.2f}° [{r.rmse_ci_low:.2f}, {r.rmse_ci_high:.2f}], MAE {r.mae:.2f}°, 10° 이내 {r.within10:.1%}"


def render(partial):
    path = OUTPUT / ("partial_tables" if partial else "tables")
    summary = pd.read_csv(path / "summary.csv")
    overall = summary.query("breakdown == 'overall'")
    cross = overall.query("stage == 'cross' and subjects == 10 and seeds == 3")
    direct = overall.query("stage == 'direct' and subjects == 10 and seeds == 3")
    context = overall.query("stage == 'context' and subjects == 10 and seeds == 3")
    tests = json.loads((path / "inference.json").read_text(encoding="utf-8"))
    counts = completed_counts()
    if not partial and not all(a == b for a, b in counts.values()):
        raise ValueError(f"Full report requested before all stages completed: {counts}")
    pieces = ["# sEMG 팔꿈치 연속 각도 추정 추가 실험 결과"]
    if partial:
        pieces.append("진행 중 분석본이다. 시험 피험자 10명과 시드 3개가 모두 완료된 셀만 결과 문장에 사용했다.")
    pieces += ["## 연구 범위와 검증 상태",
               section_table(("실험", "완료 fit", "예정 fit"),
                             [(k, a, b) for k, (a, b) in counts.items()]),
               "Toro 10명의 60개 원시 기록과 기존 IMU 자료를 대조했다. 이전 코드와 결과는 보존했다. "
               "기본 교차 비교의 11,070개 평가 시점은 세 부하 및 0–90°를 포함한다. "
               "무부하 직접 비교는 0–120°의 11,645개 시점을 사용했다. 기록·피험자 분할로 "
               "중첩 창이 서로 다른 분할을 공유하지 않도록 했다. 명목 1,024 Hz에서 환산한 시각이다. "
               "[자료 검증](data_audit.json) · [이전 필터·보간 확인](legacy_signal_audit.json) · "
               "[평가 설계](PROTOCOL_KO.md) · [선행연구](../SEMG_elbow_literature_novelty_review.md)",
               "기존 결과의 시간 문맥 MLP 7.53° RMSE, 5.60° MAE, R² 0.912, 10° 이내 83.5%, 15° 이내 93.8%는 초안과 집계표에서 일치했다. "
               "기존 계산 기록에는 특징 0.60 ms, 캐시 문맥 결합 0.001 ms, CPU 1스레드 순전파 0.031 ms가 저장되어 있다. "
               "57,985개 파라미터는 기존 387→128→64→1에서 재계산했다. 0.63 ms는 두 주요 항목의 반올림 합이며 "
               "현재 연구와 필터 범위 및 포함 항목이 다르다. 고정 시간표에서 수행한 기존 별도 점검은 RMSE 8.36→8.24°, p=0.375였다. "
               "[기존 오차 표](<C:/Users/user/Desktop/new/toro_loso_benchmark/table.md>) · "
               "[기존 계산 시간](<C:/Users/user/Desktop/new/toro_loso_benchmark/per_angle.md>) · "
               "[시간표 고정 점검](../toro_continuous_afe159cb/summary.json)"]

    if not cross.empty:
        pieces.append("## 모델 구조와 전체 참조 길이")
        h1 = tests.get("H1")
        fastest = cross.dropna(subset=["processing_median_ms"]) if "processing_median_ms" in cross else pd.DataFrame()
        if h1:
            pieces.append(f"피험자 단위 구조 × 길이 검정에서 상호작용 크기는 "
                          f"{h1['between_condition_rmse_interaction_deg']:.3f}°, 정확 p={h1['p_exact']:.4f}였다. "
                          "10명의 LOSO 예측을 분석했으며 피험자 간 데이터를 독립적으로 새로 수집한 확증은 아니다.")
            if h1["p_exact"] < .05:
                pieces.append("이 실험에서 길이에 따른 RMSE 변화는 구조에 따라 달랐다. 효과의 크기는 위 상호작용 추정치와 피험자별 차이로 판단한다.")
            else:
                pieces.append("이번 표본과 비교 설정에서는 모델 구조에 따라 길이 효과가 다르다는 통계적 근거가 충분하지 않았다.")
        sensitivity = tests.get("H1_exploratory_sensitivity")
        if sensitivity:
            reduced = sensitivity["no_1d_cnn"]
            shorter = sensitivity["up_to_1000_ms"]
            pieces.append(f"사후 민감도 분석에서 1D CNN을 제외하면 상호작용 크기는 "
                          f"{reduced['between_condition_rmse_interaction_deg']:.3f}° (p={reduced['p_exact']:.4f}), "
                          f"1,000 ms 이하만 포함하면 {shorter['between_condition_rmse_interaction_deg']:.3f}° "
                          f"(p={shorter['p_exact']:.4f})였다. 이 분석은 긴 창에서 오차가 다시 커진 1D CNN이 "
                          "전체 상호작용 크기에 일부 영향을 준다는 점을 보여준다.")
        h2 = next((i for i in tests["contrasts"] if i["contrast"].startswith("H2")), None)
        if h2:
            pieces.append(f"100→600 ms의 100 ms당 RMSE 개선과 600→2,000 ms의 개선 차이는 "
                          f"{h2['mean_difference']:+.3f}° "
                          f"[{h2['ci_low']:.3f}, {h2['ci_high']:.3f}], p={h2['p_exact']:.4f}였다.")
        chosen = cross.loc[cross.groupby("family").rmse.idxmin()].sort_values("rmse")
        pieces.append(section_table(("모델", "관측 RMSE 최저 길이 (ms)", "MAE (°)", "RMSE (°)", "R²",
                                    "±10°", "±15°", "학습 가능 파라미터", "처리 중앙값 (ms)"),
            [(LABELS[r.family], r.ms, number(r.mae), number(r.rmse), number(r.r2, 3),
              f"{r.within10:.1%}", f"{r.within15:.1%}", f"{r.trainable_parameters:,}",
              number(getattr(r, "processing_median_ms", np.nan), 3))
             for r in chosen.itertuples()]))
        pieces.append("위 길이는 시험한 격자에서 각 모델의 RMSE가 가장 낮은 지점이다. "
                      "여러 길이 중 관측된 최솟값이므로 별도 독립 데이터에서 보장되는 값으로 해석하지 않는다.")
        if not fastest.empty:
            best_time = fastest.loc[fastest.processing_median_ms.idxmin()]
            pareto = pd.read_csv(path / "pareto.csv")
            pieces.append(f"동일 CPU 배치 1에서 소프트웨어 처리가 가장 빨랐던 관측 조건은 "
                          f"{LABELS[best_time.family]} {best_time.ms} ms "
                          f"({best_time.processing_median_ms:.3f} ms, RMSE {best_time.rmse:.2f}°)였다. "
                          f"네 가지 비용·성능 조건의 Pareto 전선에는 {int(pareto.pareto_efficient.sum())}개 조합이 남았다. "
                          "측정 타이머는 입력 버퍼가 준비된 시점부터 모델 출력까지다.")
            pieces.append("같은 길이에서 구조별 파라미터 수와 RMSE의 순위 관계도 계산했다. "
                          "MLP와 위치 임베딩을 사용하는 Transformer의 파라미터 수는 길이에 따라 변하므로, "
                          "길이가 다른 결과를 섞어서 파라미터 자체의 효과로 해석하기 어렵다. "
                          "[동일 길이의 비용–오차 연관성](tables/cost_accuracy_associations.csv)")
        minimum_file = path / "minimum_windows.csv"
        if minimum_file.stat().st_size > 10:
            minimum = pd.read_csv(minimum_file)
            target_table = minimum.pivot(index="family", columns="target", values="minimum_ms")
            pieces.append("다음 표는 피험자 평균 10° 이내 비율의 목표를 만족한 가장 짧은 **시험 길이(ms)**다. "
                          "‘미달’은 시험 구간 어디에서도 도달하지 못한 경우다. "
                          "부트스트랩 기준 충족 비율과 조건부 최소 길이 구간은 별도 CSV에 담았다.")
            pieces.append(section_table(("모델", *[f"{p:.0%}" for p in target_table.columns]),
                                        [(LABELS[k], *[int(x) if pd.notna(x) else "미달" for x in values])
                                         for k, values in target_table.iterrows()]))

    if not direct.empty:
        pieces.append("## Ruelas 기반 CNN–LSTM과 MLP")
        items = []
        for r in direct.sort_values(["kind", "family", "preprocess", "split"]).itertuples():
            prep = "20–450 Hz" if r.preprocess == "band20" else "Ruelas 기반 필터"
            split = "LOSO" if r.split == "loso" else "기록 70/20/10"
            items.append((LABELS[r.family], prep, split, f"{r.mae:.2f}", f"{r.rmse:.2f}",
                          f"{r.within10:.1%}", r.trainable_parameters))
        pieces.append(section_table(("모델", "전처리", "분할", "MAE (°)", "RMSE (°)", "±10°", "학습 가능 파라미터"), items))
        rank = tests.get("H4_ranking")
        if rank:
            pieces.append(f"동일 평가 행에서 여섯 직접 비교 구현의 방식별 RMSE 순위 Spearman 상관은 "
                          f"{rank['spearman']:.3f}이었다. 원시 파형 CNN–LSTM과 특징차 MLP 비교에는 입력 표현 차이가 포함된다. "
                          "공통 블록 특징 쌍은 표현을 맞춘 구조 비교다. 원 연구의 R² 0.9517과 MAE/RMSE는 모델·분할·단위 차이가 있어 "
                          "동일 성능을 다시 얻었는지 판단하는 기준으로 쓰지 않았다.")
            differences = [i for i in tests["contrasts"] if i["contrast"].startswith("H4")]
            if differences:
                values = [r["mean_difference"] for r in differences]
                pieces.append(f"각 직접 비교 조건의 LOSO − 기록 분할 RMSE 차이는 {min(values):+.2f}°에서 "
                              f"{max(values):+.2f}°였다. 피험자별 대응 검정과 보정 p는 가설 대비표에 실었다.")
        filters = {r["contrast"]: r["mean_difference"] for r in tests["contrasts"]
                   if r["contrast"].startswith("Exploratory_loso")}
        if filters:
            cnn = filters["Exploratory_loso_cnn_lstm_filter_change"]
            mlp = filters["Exploratory_loso_context_mlp_filter_change"]
            pieces.append(f"20–450 Hz에서 Ruelas 기반 필터로 바꾸자 LOSO RMSE가 파형 CNN–LSTM에서 {cnn:+.2f}°, "
                          f"시간 문맥 MLP에서 {mlp:+.2f}° 달라졌다. 노치·TKEO·대역통과 방식이 함께 바뀌므로 "
                          "이 차이를 개별 처리 단계에 귀속할 수 없다.")
        angle = summary.query("stage == 'direct' and split == 'loso' and breakdown == 'angle_range' "
                              "and preprocess == 'band20' and family in ['ruelas', 'context_mlp']")
        if not angle.empty:
            pieces.append("같은 무부하 LOSO 예측을 실제 각도 범위로 나눈 기술 통계다. "
                          "각도 범위에 따라 다시 학습한 결과와는 구분한다.")
            pieces.append(section_table(("모델", "시험 각도", "피험자 수", "RMSE (°)"),
                [(LABELS[r.family], "0–90°" if r.level == 0 else "90° 초과–120°",
                  r.subjects, number(r.rmse)) for r in angle.itertuples()]))
        load = summary.query("stage == 'cross' and breakdown == 'load_g' and ms == 600")
        if not load.empty:
            matrix = load.pivot(index="family", columns="level", values="rmse")
            pieces.append("세 부하를 함께 학습한 600 ms 모델의 부하별 평가다. "
                          "시험 부하별 오차 기술 통계이며 새로운 부하를 학습에서 제외한 평가와 구분한다.")
            pieces.append(section_table(("모델", *[f"{m} g RMSE (°)" for m in matrix.columns]),
                                        [(LABELS[k], *[number(x) for x in values])
                                         for k, values in matrix.iterrows()]))
    if not context.empty:
        pieces.append("## 시간 문맥의 효과")
        names = {"ctx_delta": "특징차 MLP", "ctx_concat": "특징 연결 MLP",
                 "ctx_full": "전체 기본창 특징 MLP", "frames": "공통 특징 CNN–LSTM"}
        items = [(names[r.kind] if r.lags or r.kind != "ctx_delta" else "과거 창 없는 특징 MLP",
                  r.lags, r.base_ms, r.ms, f"{r.rmse:.2f}", f"{r.within10:.1%}")
                 for r in context.sort_values(["kind", "ms"]).itertuples()]
        pieces.append(section_table(("표현", "과거 창", "기본창 (ms)", "참조 길이 (ms)", "RMSE (°)", "±10°"), items))
        options = context.query("ms == 800")
        for r in options.itertuples():
            if r.kind == "ctx_delta":
                pieces.append("800 ms 일치 조건의 특징차 MLP는 " + metric_text(r) + "이었다. "
                              "전체창 MLP를 비교하면 동일 길이에서의 설계 차이를 볼 수 있고, 단순 연결과 비교하면 가역 표현 변경에 따른 차이를 볼 수 있다.")
        for contrast in tests["contrasts"]:
            if contrast["contrast"].startswith("H5"):
                comparator = contrast["contrast"].split("_minus_")[1]
                label = ("전체창 특징 MLP" if "ctx_full" in comparator else
                         "단순 연결 MLP" if "ctx_concat" in comparator else "공통 특징 CNN–LSTM")
                pieces.append(f"특징차 MLP − {label}의 대응 RMSE 차이는 {contrast['mean_difference']:+.2f}° "
                              f"[{contrast['ci_low']:.2f}, {contrast['ci_high']:.2f}], "
                              f"Holm 보정 p={contrast['p_holm_within_hypothesis']:.4f}였다.")
        if "processing_median_ms" in context and not cross.empty:
            context_row = context.query("ms == 800 and kind == 'ctx_delta'").iloc[0]
            comparisons = cross.query("ms == 800").sort_values("processing_median_ms")
            if len(comparisons) and pd.notna(context_row.processing_median_ms):
                pieces.append(f"같은 800 ms에서 특징차 MLP의 처리 중앙값은 {context_row.processing_median_ms:.3f} ms였다. "
                              "이 구현은 한 버퍼 내의 과거 특징을 다시 계산한다. 이전 초안이 사용한 특징 캐시를 적용했을 때의 시간은 이 표에 포함하지 않았다.")
                pieces.append(section_table(("모델", "800 ms RMSE (°)", "처리 중앙값 (ms)", "학습 가능 파라미터"),
                                            [(LABELS[r.family], number(r.rmse), number(r.processing_median_ms, 3),
                                              r.trainable_parameters) for r in comparisons.itertuples()]))
    if not partial:
        pieces += ["## 교수님 피드백에 대한 답",
                   "선행연구에 입력창 탐색, 새 피험자 비교, 계산 시간 측정 사례가 각각 있다. 이번 연구에서는 동일한 2채널 데이터, "
                   "시험 시점, 피험자 분할 아래 여섯 구조의 입력 이력 × 배치 1 계산 비용을 교차 평가했고, "
                   "같은 이력에서 시간 문맥 표현의 효과를 따로 대조했다. 위 상호작용과 목표별 최소 길이의 불확실성이 "
                   "기여 범위를 정한다. 1초는 비교 지점 중 하나다. 모델 폭을 모두 같게 설정하거나 모델별 최대 성능을 탐색한 연구는 아니다.",
                   "실제 장치에 센서를 연결한 구동 지연은 측정하지 않았다. 오프라인 정렬 결과는 파형 시각의 이산 격자에서 관측된 "
                   "오차 변화이며 물리적 지연과는 구분한다. 10명의 편의 표본, 고정된 모델 폭·학습 설정, 이전부터 탐색한 공개 자료를 사용했으므로 "
                   "외부 피험자·세션·장비로 일반화하기 전에 검증이 필요하다."]
    pieces += ["## 재현 자료",
               f"[전체 결과표]({path.name}/summary.csv) · [피험자·각도·부하별]({path.name}/by_subject.csv) · "
               f"[개별 학습 결과]({path.name}/by_fit.csv) · [가설 대비]({path.name}/inference.json) · "
               f"[오프라인 정렬]({path.name}/offline_alignment.csv)",
               "[입력·모델 선정 근거와 구현 설정](PROTOCOL_KO.md) · [실행 코드](../../work/semg_elbow_factorial)"]
    if not partial:
        pieces.append("[6종 모델 최종 비교표](tables/main_comparison.csv) · "
                      "[동일 조건 Ruelas 비교표](tables/direct_comparison.csv) · "
                      "[최소 입력 길이](tables/minimum_windows.csv) · [Pareto](tables/pareto.csv) · "
                      "[CPU 실측표](costs.csv) · [논문용 그림](figures)")
    return "\n\n".join(pieces) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    target = OUTPUT / ("PROGRESS_KO.md" if args.partial else "REPORT_KO.md")
    target.write_text(render(args.partial), encoding="utf-8")
    print(target.name)

