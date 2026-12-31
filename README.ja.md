<p align="center">
  <a href="./README.md">English</a> |
  <a href="./README.ko.md">한국어</a> |
  <strong>日本語</strong> |
  <a href="./README.zh-CN.md">简体中文</a> |
  <a href="./README.es.md">Español</a> |
  <a href="./README.de.md">Deutsch</a> |
  <a href="./README.fr.md">Français</a>
</p>

# 知識蒸留による sEMG 肘角度推定

[結果 CSV](results/six-family/comparison.csv) · [再現](docs/REPRODUCIBILITY.md) · [CI](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml) · [インタラクティブ比較](https://homesweetlove.github.io/work.html#semg)

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14.0-EE4C2C?logo=pytorch&logoColor=white)](semg_distillation_study/environment_versions.json)
[![sEMG](https://img.shields.io/badge/sEMG-elbow%20angle-0A7F8C)](semg_distillation_study/FEATURE_CONTRACT.md)
[![Knowledge Distillation](https://img.shields.io/badge/Knowledge%20Distillation-6%20families-6F42C1)](results/six-family/README.md)
[![Verify archived metrics](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml/badge.svg)](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml)

4チャネル表面 EMG からの肘角度回帰について、直接学習と同一系列の知識蒸留を参加者単位で比較します。

各系列は、大規模な教師、ラベルのみで学習した小型の生徒、教師の予測で学習した同一の小型生徒として評価します。蒸留の重みは 0.5 に固定します。

## 実験パイプライン

```mermaid
flowchart TD
    raw["生の 4チャネル sEMG<br/>上腕二頭筋 短頭/長頭、上腕三頭筋 長頭/外側頭"]
    prep["前処理<br/>20-450 Hz 因果バンドパス<br/>200 ms RMS, MAV, 平均絶対差分<br/>100 ms 間隔の 21 x 12 対数特徴履歴"]
    cv["参加者単位 CV<br/>30名、5分割<br/>学習 24 / ホールドアウト 6"]
    teachers["固定分割教師<br/>GRU, MLP, Transformer, LSTM, TCN, CNN1D"]
    direct["小型生徒<br/>直接学習、重み 0.0"]
    kd["小型生徒<br/>知識蒸留、重み 0.5"]
    eval["評価<br/>人マクロ MAE/RMSE<br/>対応のある KD 効果<br/>CPU 推論時間"]

    raw --> prep --> cv --> teachers
    teachers --> direct
    teachers --> kd
    direct --> eval
    kd --> eval
```

入力は生の電圧ではなく、抽出された特徴です。各系列は `[N, 21, 12]` で、100 ms 間隔の 2.0 s の因果履歴です。正規化は各分割の学習参加者 24名に合わせて適合します。列の順序と単位の全体は [FEATURE_CONTRACT.md](semg_distillation_study/FEATURE_CONTRACT.md) にあります。

| 設定 | 値 |
|---|---|
| ソースデータ | [Mechtenberg et al. (2023)](https://doi.org/10.57720/2290)、開発参加者 30名 |
| 分割 | 参加者単位の 5分割。各人は 1回ホールドアウト |
| 生徒 seed | `20261113`, `20261129`, `20261207` |
| 蒸留損失 | 標準化した角度に対する `0.5 * MSE(label) + 0.5 * MSE(teacher)` |
| 学習 | AdamW, lr `0.001`, batch `512`, 最大 12 epoch, patience 4 |
| 生徒条件 | 180 = 6 families × 5 folds × 3 seeds × 2 weights |
| 適合 | 新規 90 (LSTM, TCN, CNN1D) + 検証後に再利用 90 (GRU, MLP, Transformer) |
| 範囲 | 固定分割教師を用いた開発 CV。独立試験は未実施。 |

チェックポイント選択とスコアリングに同じ開発分割を使いました。これらの数値は独立試験の結果ではありません。

## 検証済みの実験結果

[`scripts/verify_results.py`](scripts/verify_results.py) により、生徒行 1,080、教師行 180、タイミングログ 210 から再計算しました。MAE 減少は直接 MAE から蒸留 MAE を引いた値です。正の値は蒸留に有利です。

| Family | Teacher MAE | Direct MAE | Distilled MAE | MAE reduction | Distilled CPU median |
|---|---:|---:|---:|---:|---:|
| GRU | 18.268° | 18.372° | **18.155°** | +0.217° | 0.317 ms |
| MLP | 18.576° | 18.375° | 18.267° | +0.108° | 0.028 ms |
| Transformer | 18.632° | 18.763° | 18.401° | **+0.362°** | 0.139 ms |
| LSTM | 19.154° | 18.835° | 18.669° | +0.166° | 0.119 ms |
| TCN | 19.215° | 18.522° | 18.529° | −0.007° | 0.206 ms |
| CNN1D | 19.823° | 19.808° | 19.680° | +0.128° | 0.064 ms |

5系列は平均して改善しました。TCN はわずかに悪化しました。GRU の蒸留 MAE が最も低かったです。Transformer の対応のある利得が最も大きかったです。

| Family | Direct → distilled RMSE | Individual 95% CI | Bonferroni 95% CI | People improved | Teacher / distilled params | Teacher → distilled speedup |
|---|---:|---:|---:|---:|---:|---:|
| GRU | 23.478° → 23.228° | [+0.045, +0.382] | [−0.018, +0.442] | 20/30 | 153,729 / 2,761 | 2.59× |
| MLP | 23.563° → 23.491° | [−0.102, +0.309] | [−0.172, +0.379] | 17/30 | 97,793 / 8,641 | 1.09× |
| Transformer | 24.053° → 23.597° | [+0.121, +0.602] | **[+0.030, +0.692]** | 23/30 | 269,441 / 9,665 | 2.29× |
| LSTM | 23.968° → 23.830° | [−0.007, +0.315] | [−0.071, +0.356] | 23/30 | 204,929 / 3,673 | 2.67× |
| TCN | 23.776° → 23.792° | [−0.168, +0.157] | [−0.215, +0.220] | 13/30 | 154,369 / 3,169 | 3.97× |
| CNN1D | 25.070° → 24.879° | [−0.160, +0.381] | [−0.257, +0.449] | 18/30 | 45,121 / 1,161 | 1.26× |

区間は 3つの生徒 seed を平均したあとの人単位ブートストラップであり、固定教師と開発分割に条件付きです。6系列にわたる Bonferroni 補正のあと、0 を含まないのは Transformer の区間だけです。

CPU 時間はモデルの順伝播のみです: 4 threads, float32, batch 1, warmup 30回 + 測定反復 200回。報告値はチェックポイントごとの中央値の中央値です。センサ取得と特徴抽出は除外します。1.09–3.97× の高速化は、教師対生徒のサイズ効果です。蒸留は同じサイズの直接生徒に対して採点します。

![6系列の角度誤差、対応のある蒸留効果、CPU 推論時間](results/six-family/six_family_comparison.png)

MAE/RMSE、区間、タイミング、学習段階のコストの全体: [results/six-family/README.md](results/six-family/README.md)。

## クイックスタート / 再現性

公開クローン: 保管された表を再計算します。特徴配列やチェックポイントは不要です。

```sh
python -m pip install numpy==2.3.5
python scripts/verify_results.py
python -m unittest discover -s scripts -p test_holdout.py -v
```

期待される検証行:

```text
Verified six families: 1,080 student and 180 teacher metric rows, paired intervals, and 210 timing logs.
```

CI は Python 3.12 で同じコマンドを実行します。元の学習環境は Windows, Python 3.14.7, PyTorch 2.14.0+cpu, NumPy 2.5.3 でした ([environment_versions.json](semg_distillation_study/environment_versions.json))。

再学習にはローカルアーカイブ `SEMG_SIX_FAMILY_FULL.zip` (SHA-256 `9ac6424b4798c5a22e4df997d5a155fd34430e92c2e35ec2e3c914612e4fb8e4`) が必要です。展開したあと、そのアーカイブの `semg_distillation_study` フォルダから次を実行してください:

```sh
python -B run_six_family.py
python -B audit_six_family.py
python -B report_six_family.py
python -B verify_six_family_examples.py
```

ホールドアウト ID の重複チェックは、同じ数値の研究 ID を再利用するコホートにのみ適用します。ID ファイルはリポジトリの外に置いてください:

```sh
python scripts/check_holdout.py ../candidate_ids.txt --expected 10
```

20名のコホートには `--expected 20` を使ってください。このチェックは ID の重複のみを確認します。

詳細、アーカイブのハッシュ、残りの独立試験手順: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)。

## リポジトリ構成

```text
.
├── README.md                          English landing page
├── README.ko.md                       Korean landing page
├── README.en.md                       Short English summary
├── docs/
│   ├── REPRODUCIBILITY.md             Table recompute, archives, holdout ID check
│   └── MANUSCRIPT.md                  Research question and remaining independent test
├── results/six-family/                Verified tables, figure, protocol, timing logs
├── scripts/
│   ├── verify_results.py              Recompute MAE/RMSE, intervals, and timings
│   ├── check_holdout.py               Local participant-ID overlap check
│   └── test_holdout.py                Holdout-check unit tests
├── semg_distillation_study/           Training, audit, and reporting code
├── toro_elbow_angle_kci/              Separate 10-person Toro LOSO study
└── 2026-12-04/                        Archived Toro elbow-angle snapshot
```

## 別の研究

このページの表は Mechtenberg et al. (2023) と参加者単位の開発 CV を使います。[Toro 研究](2026-12-04/README.md) と [`toro_elbow_angle_kci/`](toro_elbow_angle_kci/README.md) は異なるデータセット、チャネル、評価プロトコルを使います。それらの誤差はそれぞれの報告書に属します。

## データ

開発特徴は公開されている Mechtenberg, Grimmelsmann, Meyer, and Schneider (2023) の記録に由来します: [doi:10.57720/2290](https://doi.org/10.57720/2290)。データセットは CC BY 4.0 で公開されています。リポジトリのソフトウェアライセンスファイルはありません。

## 引用

保管された比較を使う場合は、このリポジトリとソースデータセットを引用してください:

```text
Mechtenberg M, Grimmelsmann N, Meyer HG, Schneider A.
Surface Electromyographic Recordings of the Biceps and Triceps Brachii
for Various Postures, Motion Velocities and Load Conditions.
FH Bielefeld; 2023. doi:10.57720/2290
```
