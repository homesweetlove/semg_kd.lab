# 실행 및 재현

명령은 이 날짜 폴더에서 실행합니다. 원 실행은 Windows, Python 3.14.7, PyTorch 2.14.0 CPU 빌드에서 수행했습니다. 의존성 버전은 [requirements.txt](requirements.txt)에 있습니다. CPU 휠이 별도 색인에서 제공되는 환경에서는 PyTorch의 CPU 빌드를 설치합니다. PDF 변환에는 Windows의 Microsoft Word와 pywin32가 필요하고, 보존된 PDF 열기와 검증에는 Word가 필요하지 않습니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
Get-ChildItem data/cache_archives -Filter *.zip | ForEach-Object { python -m zipfile -e $_.FullName . }
```

ZIP은 실험 단계별 중간 배열의 스냅샷입니다. 파일·폴더 구조를 유지하여 풀면 `work/<단계>/cache`가 생깁니다. 원시 입력을 다시 생성하려면 아래 `prepare` 명령을 사용합니다. 데이터 출처와 가공 상태는 [라이선스](DATA_LICENSE.md) 및 각 단계의 감사 JSON에 있습니다.

## 저장된 결과 검증

```powershell
python work/semg_elbow_kci_final/verify.py
```

검증 프로그램은 저장 예측에서 대표 오차를 다시 산출하고 4,212회 분류, 후보 선정 규칙, 상호작용 및 원고 구조를 확인합니다. 렌더링 검토용 축소 그림은 `work/semg_elbow_kci_final/render_review`에 생성됩니다.

## 1차 교차 실험과 Ruelas CPU 비교

```powershell
python work/semg_elbow_factorial/prepare.py
foreach ($stage in 'pilot','cross','direct','context') { python work/semg_elbow_factorial/train.py --stage $stage --workers 4 }
python work/semg_elbow_factorial/measure.py
python work/semg_elbow_factorial/analyze.py
python work/semg_elbow_factorial/figures.py
python work/semg_elbow_factorial/report.py
python work/semg_elbow_factorial/verify.py
```

`train.py`는 존재하는 학습 체크포인트를 재사용합니다. `direct`는 무부하·0–120°·600 ms/40 ms에서 피험자 단위 LOSO와 기록 단위 분할을 구성합니다. `measure.py`는 실제 체크포인트를 로드하여 준비된 원시 버퍼에서 필터, 특징 계산, 정규화, 순전파 시간을 기록합니다. 명목 1,024 Hz에서 600 ms에 대응하는 614샘플은 약 599.61 ms입니다. CPU 측정에서는 그 입력 버퍼가 이미 준비되어 있습니다.

## 추가 대조와 통계 검증

```powershell
python work/semg_elbow_validation/audit_existing.py
python work/semg_elbow_validation/prepare_inputs.py
python work/semg_elbow_validation/run_controls.py --workers 4
python work/semg_elbow_validation/budget_correction.py
python work/semg_elbow_validation/diagnostic.py
python work/semg_elbow_validation/measure_controls.py
python work/semg_elbow_validation/aggregate.py
python work/semg_elbow_validation/figures.py
python work/semg_elbow_validation/deliver.py
python work/semg_elbow_validation/verify_delivery.py
```

이 단계의 전체 결과에는 기록 단위 분할, 연속 필터, 참값으로 과거 창을 고르는 진단도 포함됩니다. 결과별 사용 범위는 [감사표](outputs/semg_elbow_kci_final/archived_fit_classification.csv)에 기록했습니다. 기록 분할의 오차는 새 피험자 결과와 분리합니다.

## 최종 평가 및 원고 작업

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

색인, 체크포인트, 결과 CSV는 이미 포함되어 있습니다. 명령을 실행하면 해당 단계의 파생 결과가 갱신되므로 원래 숫자를 보존하려면 별도 복사본에서 실행합니다. 새 CPU 계측의 시간은 하드웨어와 시스템 부하에 따라 달라집니다. 원고의 CPU 수치는 보존된 계측에서 얻었습니다. 새로 계측한 값을 정식 원고에 반영하려면 표와 본문도 함께 갱신합니다.

## 역사적 MLP 고정 시계 재검증

```powershell
python outputs/toro_continuous_afe159cb/run.py --data data/legacy --out work/legacy_clock_recheck
```

초기 129특징 구현과 저장 결과는 `data/legacy`에 있습니다. 역사적 비교는 최종 MLP 선택·시험 절차와 별개입니다. 배포용 복사본에서 입력 경로를 이 날짜 폴더 기준으로 조정했습니다. 이 경로 수정은 문헌과 이전 감사 기록에 들어간 원 실행 환경의 경로 및 해시에는 소급하지 않았습니다.
