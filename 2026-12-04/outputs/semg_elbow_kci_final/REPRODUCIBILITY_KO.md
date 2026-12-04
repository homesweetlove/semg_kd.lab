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
