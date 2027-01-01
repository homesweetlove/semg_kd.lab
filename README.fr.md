<p align="center">
  <a href="./README.md">English</a> |
  <a href="./README.ko.md">한국어</a> |
  <a href="./README.ja.md">日本語</a> |
  <a href="./README.zh-CN.md">简体中文</a> |
  <a href="./README.es.md">Español</a> |
  <a href="./README.de.md">Deutsch</a> |
  <strong>Français</strong>
</p>

# Estimation de l'angle du coude à partir de sEMG par distillation de connaissances

[CSV des résultats](results/six-family/comparison.csv) · [Reproduction](docs/REPRODUCIBILITY.md) · [CI](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml) · [Comparaison interactive](https://homesweetlove.github.io/work.html#semg)

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14.0-EE4C2C?logo=pytorch&logoColor=white)](semg_distillation_study/environment_versions.json)
[![sEMG](https://img.shields.io/badge/sEMG-elbow%20angle-0A7F8C)](semg_distillation_study/FEATURE_CONTRACT.md)
[![Knowledge Distillation](https://img.shields.io/badge/Knowledge%20Distillation-6%20families-6F42C1)](results/six-family/README.md)
[![Verify archived metrics](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml/badge.svg)](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml)

Comparaison au niveau des participants entre l'entraînement direct et la distillation de connaissances de la même famille pour la régression de l'angle du coude à partir d'EMG de surface à quatre canaux.

Chaque famille est évaluée comme un enseignant de grande taille, un élève de petite taille entraîné uniquement sur les étiquettes, et le même élève de petite taille entraîné avec les prédictions de l'enseignant. La distillation utilise un poids fixe de 0.5.

## Pipeline expérimental

```mermaid
flowchart TD
    raw["sEMG brut à 4 canaux<br/>biceps court/long, triceps long/latéral"]
    prep["Prétraitement<br/>passe-bande causal 20-450 Hz<br/>RMS, MAV et différence absolue moyenne sur 200 ms<br/>historique de 21 x 12 caractéristiques logarithmiques à 100 ms"]
    cv["CV au niveau des participants<br/>30 personnes, 5 plis<br/>24 en entraînement / 6 retenues"]
    teachers["Enseignants fixes par pli<br/>GRU, MLP, Transformer, LSTM, TCN, CNN1D"]
    direct["Petit élève<br/>entraînement direct, poids 0.0"]
    kd["Petit élève<br/>distillation de connaissances, poids 0.5"]
    eval["Évaluation<br/>MAE/RMSE macro par personne<br/>effet KD apparié<br/>temps d'inférence CPU"]

    raw --> prep --> cv --> teachers
    teachers --> direct
    teachers --> kd
    direct --> eval
    kd --> eval
```

Les entrées sont des caractéristiques extraites, et non des tensions brutes. Chaque séquence est `[N, 21, 12]` : 2.0 s d'historique causal avec un pas de 100 ms. La normalisation est ajustée sur les 24 participants d'entraînement de chaque pli. L'ordre complet des colonnes et les unités figurent dans [FEATURE_CONTRACT.md](semg_distillation_study/FEATURE_CONTRACT.md).

| Paramètre | Valeur |
|---|---|
| Données sources | [Mechtenberg et al. (2023)](https://doi.org/10.57720/2290), 30 participants de développement |
| Découpage | 5 plis au niveau des participants ; chaque personne est retenue une fois |
| Seeds de l'élève | `20261113`, `20261129`, `20261207` |
| Perte de distillation | `0.5 * MSE(label) + 0.5 * MSE(teacher)` sur les angles standardisés |
| Entraînement | AdamW, lr `0.001`, batch `512`, 12 epochs max, patience 4 |
| Conditions de l'élève | 180 = 6 families × 5 folds × 3 seeds × 2 weights |
| Ajustements | 90 nouveaux (LSTM, TCN, CNN1D) + 90 réutilisés après vérification (GRU, MLP, Transformer) |
| Portée | CV de développement avec enseignants fixes par pli. Test indépendant non exécuté. |

Les mêmes plis de développement ont servi à la sélection des checkpoints et au scoring. Ces chiffres ne sont pas des résultats de test indépendant.

## Résultats expérimentaux vérifiés

Recalculés à partir de 1,080 lignes d'élèves, 180 lignes d'enseignants et 210 journaux de temps par [`scripts/verify_results.py`](scripts/verify_results.py). La réduction de MAE est le MAE direct moins le MAE distillé. Les valeurs positives favorisent la distillation.

| Family | Teacher MAE | Direct MAE | Distilled MAE | MAE reduction | Distilled CPU median |
|---|---:|---:|---:|---:|---:|
| GRU | 18.268° | 18.372° | **18.155°** | +0.217° | 0.317 ms |
| MLP | 18.576° | 18.375° | 18.267° | +0.108° | 0.028 ms |
| Transformer | 18.632° | 18.763° | 18.401° | **+0.362°** | 0.139 ms |
| LSTM | 19.154° | 18.835° | 18.669° | +0.166° | 0.119 ms |
| TCN | 19.215° | 18.522° | 18.529° | −0.007° | 0.206 ms |
| CNN1D | 19.823° | 19.808° | 19.680° | +0.128° | 0.064 ms |

Cinq familles se sont améliorées en moyenne. TCN a légèrement empiré. GRU a eu le MAE distillé le plus bas. Transformer a eu le plus grand gain apparié.

| Family | Direct → distilled RMSE | Individual 95% CI | Bonferroni 95% CI | People improved | Teacher / distilled params | Teacher → distilled speedup |
|---|---:|---:|---:|---:|---:|---:|
| GRU | 23.478° → 23.228° | [+0.045, +0.382] | [−0.018, +0.442] | 20/30 | 153,729 / 2,761 | 2.59× |
| MLP | 23.563° → 23.491° | [−0.102, +0.309] | [−0.172, +0.379] | 17/30 | 97,793 / 8,641 | 1.09× |
| Transformer | 24.053° → 23.597° | [+0.121, +0.602] | **[+0.030, +0.692]** | 23/30 | 269,441 / 9,665 | 2.29× |
| LSTM | 23.968° → 23.830° | [−0.007, +0.315] | [−0.071, +0.356] | 23/30 | 204,929 / 3,673 | 2.67× |
| TCN | 23.776° → 23.792° | [−0.168, +0.157] | [−0.215, +0.220] | 13/30 | 154,369 / 3,169 | 3.97× |
| CNN1D | 25.070° → 24.879° | [−0.160, +0.381] | [−0.257, +0.449] | 18/30 | 45,121 / 1,161 | 1.26× |

Les intervalles sont des bootstraps au niveau des personnes après moyenne des trois seeds de l'élève, conditionnels aux enseignants fixes et aux plis de développement. Après correction de Bonferroni sur six familles, seul l'intervalle de Transformer exclut zéro.

Les temps CPU correspondent uniquement aux passes avant du modèle : 4 threads, float32, batch 1, 30 d'échauffement + 200 répétitions mesurées. Les valeurs rapportées sont la médiane des médianes par checkpoint. L'acquisition capteur et l'extraction de caractéristiques sont exclues. L'accélération de 1.09–3.97× est l'effet de taille enseignant contre élève. La distillation est notée par rapport à l'élève direct de même taille.

![Erreur d'angle, effet de distillation apparié et temps d'inférence CPU pour six familles](results/six-family/six_family_comparison.png)

MAE/RMSE complets, intervalles, temps et coûts de l'étape d'entraînement : [results/six-family/README.md](results/six-family/README.md).

## Démarrage rapide / reproductibilité

Clone public : recalculer les tableaux archivés. Aucun tableau de caractéristiques ni checkpoint n'est requis.

```sh
python -m pip install numpy==2.3.5
python scripts/verify_results.py
python -m unittest discover -s scripts -p test_holdout.py -v
```

Ligne de vérification attendue :

```text
Verified six families: 1,080 student and 180 teacher metric rows, paired intervals, and 210 timing logs.
```

La CI exécute les mêmes commandes sous Python 3.12. L'environnement d'entraînement d'origine était Windows, Python 3.14.7, PyTorch 2.14.0+cpu, NumPy 2.5.3 ([environment_versions.json](semg_distillation_study/environment_versions.json)).

Le réentraînement nécessite l'archive locale `SEMG_SIX_FAMILY_FULL.zip` (SHA-256 `9ac6424b4798c5a22e4df997d5a155fd34430e92c2e35ec2e3c914612e4fb8e4`). Après décompression, exécutez ceci depuis le dossier `semg_distillation_study` de cette archive :

```sh
python -B run_six_family.py
python -B audit_six_family.py
python -B report_six_family.py
python -B verify_six_family_examples.py
```

Le contrôle de chevauchement des ID de retenue s'applique uniquement aux cohortes qui réutilisent les mêmes ID numériques d'étude. Conservez le fichier d'ID hors du dépôt :

```sh
python scripts/check_holdout.py ../candidate_ids.txt --expected 10
```

Utilisez `--expected 20` pour une cohorte de 20 personnes. Ce contrôle vérifie uniquement le chevauchement des ID.

Détails, hashes d'archive et étapes restantes du test indépendant : [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Structure du dépôt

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

## Études distinctes

Les tableaux de cette page utilisent Mechtenberg et al. (2023) et une CV de développement au niveau des participants. L'[étude Toro](2026-12-04/README.md) et [`toro_elbow_angle_kci/`](toro_elbow_angle_kci/README.md) utilisent un jeu de données, des canaux et un protocole d'évaluation différents. Ces erreurs appartiennent à leurs propres rapports.

## Données

Les caractéristiques de développement proviennent des enregistrements publics de Mechtenberg, Grimmelsmann, Meyer, and Schneider (2023) : [doi:10.57720/2290](https://doi.org/10.57720/2290). Le jeu de données est publié sous CC BY 4.0. Aucun fichier de licence logicielle n'est présent dans le dépôt.

## Citation

Si vous utilisez la comparaison archivée, citez ce dépôt et le jeu de données source :

```text
Mechtenberg M, Grimmelsmann N, Meyer HG, Schneider A.
Surface Electromyographic Recordings of the Biceps and Triceps Brachii
for Various Postures, Motion Velocities and Load Conditions.
FH Bielefeld; 2023. doi:10.57720/2290
```
