<p align="center">
  <a href="./README.md">English</a> |
  <a href="./README.ko.md">한국어</a> |
  <a href="./README.ja.md">日本語</a> |
  <a href="./README.zh-CN.md">简体中文</a> |
  <a href="./README.es.md">Español</a> |
  <strong>Deutsch</strong> |
  <a href="./README.fr.md">Français</a>
</p>

# sEMG-Ellenbogenwinkel-Schätzung mit Wissensdestillation

[Ergebnis-CSV](results/six-family/comparison.csv) · [Reproduktion](docs/REPRODUCIBILITY.md) · [CI](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml) · [Interaktiver Vergleich](https://homesweetlove.github.io/work.html#semg)

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14.0-EE4C2C?logo=pytorch&logoColor=white)](semg_distillation_study/environment_versions.json)
[![sEMG](https://img.shields.io/badge/sEMG-elbow%20angle-0A7F8C)](semg_distillation_study/FEATURE_CONTRACT.md)
[![Knowledge Distillation](https://img.shields.io/badge/Knowledge%20Distillation-6%20families-6F42C1)](results/six-family/README.md)
[![Verify archived metrics](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml/badge.svg)](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml)

Teilnehmerbezogener Vergleich von direktem Training und Wissensdestillation derselben Familie für die Regression des Ellenbogenwinkels aus vierkanaligem Oberflächen-EMG.

Jede Familie wird als großer Lehrer, als kleiner Schüler nur mit Labels und als derselbe kleine Schüler mit Lehrervorhersagen bewertet. Die Destillation verwendet ein festes Gewicht von 0.5.

## Experimentelle Pipeline

```mermaid
flowchart TD
    raw["Rohes 4-Kanal-sEMG<br/>Bizeps kurz/lang, Trizeps lang/lateral"]
    prep["Vorverarbeitung<br/>kausaler Bandpass 20-450 Hz<br/>200 ms RMS, MAV, mittlere absolute Differenz<br/>21 x 12 Log-Merkmalshistorie im Abstand von 100 ms"]
    cv["Teilnehmerbezogene CV<br/>30 Personen, 5 Folds<br/>24 Training / 6 zurückgehalten"]
    teachers["Feste Fold-Lehrer<br/>GRU, MLP, Transformer, LSTM, TCN, CNN1D"]
    direct["Kleiner Schüler<br/>direktes Training, Gewicht 0.0"]
    kd["Kleiner Schüler<br/>Wissensdestillation, Gewicht 0.5"]
    eval["Bewertung<br/>personenmakro MAE/RMSE<br/>gepaarter KD-Effekt<br/>CPU-Inferenzzeit"]

    raw --> prep --> cv --> teachers
    teachers --> direct
    teachers --> kd
    direct --> eval
    kd --> eval
```

Die Eingaben sind extrahierte Merkmale, keine Rohspannungen. Jede Sequenz ist `[N, 21, 12]`: 2.0 s kausale Historie im Abstand von 100 ms. Die Normalisierung wird an den 24 Trainingsteilnehmern jedes Folds angepasst. Die vollständige Spaltenreihenfolge und die Einheiten stehen in [FEATURE_CONTRACT.md](semg_distillation_study/FEATURE_CONTRACT.md).

| Einstellung | Wert |
|---|---|
| Quelldaten | [Mechtenberg et al. (2023)](https://doi.org/10.57720/2290), 30 Entwicklungsteilnehmer |
| Aufteilung | 5 teilnehmerbezogene Folds; jede Person einmal zurückgehalten |
| Schüler-Seeds | `20261113`, `20261129`, `20261207` |
| Destillationsverlust | `0.5 * MSE(label) + 0.5 * MSE(teacher)` auf standardisierten Winkeln |
| Training | AdamW, lr `0.001`, batch `512`, max. 12 Epochen, patience 4 |
| Schülerbedingungen | 180 = 6 families × 5 folds × 3 seeds × 2 weights |
| Fits | 90 neu (LSTM, TCN, CNN1D) + 90 nach Prüfung wiederverwendet (GRU, MLP, Transformer) |
| Umfang | Entwicklungs-CV mit festen Fold-Lehrern. Unabhängiger Test nicht ausgeführt. |

Dieselben Entwicklungs-Folds wurden für die Checkpoint-Auswahl und die Bewertung verwendet. Diese Zahlen sind keine unabhängigen Testergebnisse.

## Verifizierte experimentelle Ergebnisse

Neu berechnet aus 1,080 Schülerzeilen, 180 Lehrerzeilen und 210 Timing-Logs durch [`scripts/verify_results.py`](scripts/verify_results.py). Die MAE-Reduktion ist direkter MAE minus destillierter MAE. Positive Werte sprechen für die Destillation.

| Family | Teacher MAE | Direct MAE | Distilled MAE | MAE reduction | Distilled CPU median |
|---|---:|---:|---:|---:|---:|
| GRU | 18.268° | 18.372° | **18.155°** | +0.217° | 0.317 ms |
| MLP | 18.576° | 18.375° | 18.267° | +0.108° | 0.028 ms |
| Transformer | 18.632° | 18.763° | 18.401° | **+0.362°** | 0.139 ms |
| LSTM | 19.154° | 18.835° | 18.669° | +0.166° | 0.119 ms |
| TCN | 19.215° | 18.522° | 18.529° | −0.007° | 0.206 ms |
| CNN1D | 19.823° | 19.808° | 19.680° | +0.128° | 0.064 ms |

Fünf Familien verbesserten sich im Mittel. TCN war etwas schlechter. GRU hatte den niedrigsten destillierten MAE. Transformer hatte den größten gepaarten Gewinn.

| Family | Direct → distilled RMSE | Individual 95% CI | Bonferroni 95% CI | People improved | Teacher / distilled params | Teacher → distilled speedup |
|---|---:|---:|---:|---:|---:|---:|
| GRU | 23.478° → 23.228° | [+0.045, +0.382] | [−0.018, +0.442] | 20/30 | 153,729 / 2,761 | 2.59× |
| MLP | 23.563° → 23.491° | [−0.102, +0.309] | [−0.172, +0.379] | 17/30 | 97,793 / 8,641 | 1.09× |
| Transformer | 24.053° → 23.597° | [+0.121, +0.602] | **[+0.030, +0.692]** | 23/30 | 269,441 / 9,665 | 2.29× |
| LSTM | 23.968° → 23.830° | [−0.007, +0.315] | [−0.071, +0.356] | 23/30 | 204,929 / 3,673 | 2.67× |
| TCN | 23.776° → 23.792° | [−0.168, +0.157] | [−0.215, +0.220] | 13/30 | 154,369 / 3,169 | 3.97× |
| CNN1D | 25.070° → 24.879° | [−0.160, +0.381] | [−0.257, +0.449] | 18/30 | 45,121 / 1,161 | 1.26× |

Die Intervalle sind personenbezogene Bootstraps nach Mittelung der drei Schüler-Seeds, bedingt auf feste Lehrer und die Entwicklungs-Folds. Nach Bonferroni-Korrektur über sechs Familien schließt nur das Transformer-Intervall die Null aus.

CPU-Zeiten umfassen nur Modell-Vorwärtsdurchläufe: 4 threads, float32, batch 1, 30 Warmup + 200 gemessene Wiederholungen. Die berichteten Werte sind der Median der Mediane je Checkpoint. Sensorerfassung und Merkmalsextraktion sind ausgeschlossen. Die Beschleunigung von 1.09–3.97× ist der Größeneffekt Lehrer gegenüber Schüler. Die Destillation wird gegen den gleich großen direkten Schüler bewertet.

![Winkelfehler, gepaarter Destillationseffekt und CPU-Inferenzzeit für sechs Familien](results/six-family/six_family_comparison.png)

Vollständige MAE/RMSE, Intervalle, Timing und Kosten der Trainingsphase: [results/six-family/README.md](results/six-family/README.md).

## Schnellstart / Reproduzierbarkeit

Öffentlicher Klon: die archivierten Tabellen neu berechnen. Merkmalsarrays oder Checkpoints sind nicht erforderlich.

```sh
python -m pip install numpy==2.3.5
python scripts/verify_results.py
python -m unittest discover -s scripts -p test_holdout.py -v
```

Erwartete Verifizierungszeile:

```text
Verified six families: 1,080 student and 180 teacher metric rows, paired intervals, and 210 timing logs.
```

CI führt dieselben Befehle unter Python 3.12 aus. Die ursprüngliche Trainingsumgebung war Windows, Python 3.14.7, PyTorch 2.14.0+cpu, NumPy 2.5.3 ([environment_versions.json](semg_distillation_study/environment_versions.json)).

Erneutes Training erfordert das lokale Archiv `SEMG_SIX_FAMILY_FULL.zip` (SHA-256 `9ac6424b4798c5a22e4df997d5a155fd34430e92c2e35ec2e3c914612e4fb8e4`). Nach dem Entpacken führen Sie dies aus dem Ordner `semg_distillation_study` dieses Archivs aus:

```sh
python -B run_six_family.py
python -B audit_six_family.py
python -B report_six_family.py
python -B verify_six_family_examples.py
```

Die Prüfung auf Überlappung der Holdout-IDs gilt nur für Kohorten, die dieselben numerischen Studien-IDs wiederverwenden. Legen Sie die ID-Datei außerhalb des Repositories ab:

```sh
python scripts/check_holdout.py ../candidate_ids.txt --expected 10
```

Verwenden Sie `--expected 20` für eine Kohorte mit 20 Personen. Dies prüft nur die ID-Überlappung.

Details, Archiv-Hashes und verbleibende Schritte des unabhängigen Tests: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Repository-Struktur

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

## Getrennte Studien

Die Tabellen auf dieser Seite verwenden Mechtenberg et al. (2023) und teilnehmerbezogene Entwicklungs-CV. Die [Toro-Studie](2026-12-04/README.md) und [`toro_elbow_angle_kci/`](toro_elbow_angle_kci/README.md) verwenden einen anderen Datensatz, andere Kanäle und ein anderes Bewertungsprotokoll. Diese Fehler gehören in ihre eigenen Berichte.

## Daten

Die Entwicklungsmerkmale stammen aus den öffentlichen Aufzeichnungen von Mechtenberg, Grimmelsmann, Meyer, and Schneider (2023): [doi:10.57720/2290](https://doi.org/10.57720/2290). Der Datensatz ist unter CC BY 4.0 veröffentlicht. Eine Softwarelizenzdatei ist im Repository nicht vorhanden.

## Zitation

Wenn Sie den archivierten Vergleich verwenden, zitieren Sie dieses Repository und den Quelldatensatz:

```text
Mechtenberg M, Grimmelsmann N, Meyer HG, Schneider A.
Surface Electromyographic Recordings of the Biceps and Triceps Brachii
for Various Postures, Motion Velocities and Load Conditions.
FH Bielefeld; 2023. doi:10.57720/2290
```
