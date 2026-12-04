# Toro 고정 7:2:1 분할

20–450 Hz 필터링 파형은 같은 상위 폴더의 toro_20_450Hz.npz에 있다. split_indices.npz의 train, validation, test는 원본 파일의 window_trial, window_end_sample, window_target_deg에 적용할 행 번호다. CSV 세 개에는 같은 행 번호와 기록 ID, 각도값이 들어 있다.

10명 60기록의 11,067개 시점을 각도별 목표 비율에 가깝게 배분했다. 같은 기록은 한 분할에만 두었으며 같은 피험자의 서로 다른 기록은 여러 분할에 있을 수 있다. 결과는 새 피험자에 대한 시험으로 해석할 수 없다.
