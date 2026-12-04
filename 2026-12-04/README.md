# 2026-12-04 · Toro 팔꿈치 각도 추정 실험

2채널 표면근전도의 팔꿈치 연속각 회귀 연구에서 사용한 데이터, 분석 코드, 학습 결과 및 KCI 원고입니다. 경로는 이 날짜 폴더 기준입니다.

| 경로 | 내용 |
|---|---|
| [실행 방법](REPRODUCE.md) | 환경 설치, 입력 배열 복원, 분석·학습·CPU 계측·그림 명령 |
| [data/toro_flex_verified](data/toro_flex_verified) | 연구에 사용한 공개 Toro 굴곡·신전 파일 60개 및 출처·원본 SHA-256 |
| [data/legacy](data/legacy) | 초기 KCI 129특징 MLP의 배열, 분할, 실행 코드, 기준 결과 |
| [data/cache_archives](data/cache_archives) | 세 단계의 저장된 중간 입력 배열. ZIP 내부 경로를 유지하여 복원 |
| [work](work) | 신호 처리, 6개 모델, 학습·계측·통계·문서 생성 코드 |
| [outputs/semg_elbow_factorial](outputs/semg_elbow_factorial) | 기본 비교 2,766회, 72셀, 무부하 직접 비교, CPU 원계측 집계 |
| [outputs/semg_elbow_validation](outputs/semg_elbow_validation) | 추가 1,446회, 파라미터·특징·과거 창 선택 대조 및 오류 교정 이력 |
| [outputs/semg_elbow_kci_final](outputs/semg_elbow_kci_final) | 최종 추가 학습 240회, 재사용 240회, 모든 시점 예측, 2,400회 CPU 계측, 최종 원고·그림 |

[Ruelas CPU 비교 요약](RUELAS_CPU_COMPARISON_KO.md)과 [직접 비교표 CSV](outputs/semg_elbow_factorial/tables/direct_comparison.csv)에는 동일 600 ms 및 무부하 LOSO에서 얻은 수치가 있습니다. `common_features`는 동일 특징을 사용한 구조 대조입니다. 준비 버퍼 기준 총 CPU 중앙값은 CNN–LSTM 0.568 ms, 블록 MLP 0.300 ms였고, RMSE는 각각 10.58°와 10.57°였습니다.

최종 중첩 평가 MLP는 MAE 6.60°, RMSE 8.95°, 10° 이내 78.2%였습니다. 원고의 이전 7.53° 수치는 정답 기반 과거 창 선택의 진단 이력으로 보존했습니다. [최종 정답 의존 감사](outputs/semg_elbow_kci_final/DATA_LEAKAGE_AUDIT_KO.md) · [최종 검증 JSON](outputs/semg_elbow_kci_final/verification.json) · [논문 PDF](outputs/semg_elbow_kci_final/KCI_PAPER_FINAL_KO.pdf)

[원자료 라이선스](DATA_LICENSE.md) · [파일 SHA-256 목록](FILE_MANIFEST.sha256)
