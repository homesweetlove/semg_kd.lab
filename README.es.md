<p align="center">
  <a href="./README.md">English</a> |
  <a href="./README.ko.md">한국어</a> |
  <a href="./README.ja.md">日本語</a> |
  <a href="./README.zh-CN.md">简体中文</a> |
  <strong>Español</strong> |
  <a href="./README.de.md">Deutsch</a> |
  <a href="./README.fr.md">Français</a>
</p>

# Estimación del ángulo del codo a partir de sEMG con destilación de conocimiento

[CSV de resultados](results/six-family/comparison.csv) · [Reproducción](docs/REPRODUCIBILITY.md) · [CI](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml) · [Comparación interactiva](https://homesweetlove.github.io/work.html#semg)

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14.0-EE4C2C?logo=pytorch&logoColor=white)](semg_distillation_study/environment_versions.json)
[![sEMG](https://img.shields.io/badge/sEMG-elbow%20angle-0A7F8C)](semg_distillation_study/FEATURE_CONTRACT.md)
[![Knowledge Distillation](https://img.shields.io/badge/Knowledge%20Distillation-6%20families-6F42C1)](results/six-family/README.md)
[![Verify archived metrics](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml/badge.svg)](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml)

Comparación a nivel de participante entre el entrenamiento directo y la destilación de conocimiento de la misma familia para la regresión del ángulo del codo a partir de EMG de superficie de cuatro canales.

Cada familia se evalúa como un profesor grande, un estudiante pequeño entrenado solo con etiquetas y el mismo estudiante pequeño entrenado con las predicciones del profesor. La destilación usa un peso fijo de 0.5.

## Canalización experimental

```mermaid
flowchart TD
    raw["sEMG crudo de 4 canales<br/>bíceps corto/largo, tríceps largo/lateral"]
    prep["Preprocesamiento<br/>paso de banda causal 20-450 Hz<br/>RMS, MAV y diferencia absoluta media de 200 ms<br/>historial de 21 x 12 características logarítmicas a 100 ms"]
    cv["CV a nivel de participante<br/>30 personas, 5 pliegues<br/>24 de entrenamiento / 6 retenidas"]
    teachers["Profesores fijos por pliegue<br/>GRU, MLP, Transformer, LSTM, TCN, CNN1D"]
    direct["Estudiante pequeño<br/>entrenamiento directo, peso 0.0"]
    kd["Estudiante pequeño<br/>destilación de conocimiento, peso 0.5"]
    eval["Evaluación<br/>MAE/RMSE macro por persona<br/>efecto KD emparejado<br/>tiempo de inferencia en CPU"]

    raw --> prep --> cv --> teachers
    teachers --> direct
    teachers --> kd
    direct --> eval
    kd --> eval
```

Las entradas son características extraídas, no voltajes crudos. Cada secuencia es `[N, 21, 12]`: 2.0 s de historial causal con espaciado de 100 ms. La normalización se ajusta sobre los 24 participantes de entrenamiento de cada pliegue. El orden completo de columnas y las unidades están en [FEATURE_CONTRACT.md](semg_distillation_study/FEATURE_CONTRACT.md).

| Ajuste | Valor |
|---|---|
| Datos de origen | [Mechtenberg et al. (2023)](https://doi.org/10.57720/2290), 30 participantes de desarrollo |
| División | 5 pliegues a nivel de participante; cada persona se retiene una vez |
| Seeds del estudiante | `20261113`, `20261129`, `20261207` |
| Pérdida de destilación | `0.5 * MSE(label) + 0.5 * MSE(teacher)` sobre ángulos estandarizados |
| Entrenamiento | AdamW, lr `0.001`, batch `512`, máximo 12 epochs, patience 4 |
| Condiciones del estudiante | 180 = 6 families × 5 folds × 3 seeds × 2 weights |
| Ajustes | 90 nuevos (LSTM, TCN, CNN1D) + 90 reutilizados tras verificación (GRU, MLP, Transformer) |
| Alcance | CV de desarrollo con profesores fijos por pliegue. No se ejecutó una prueba independiente. |

Los mismos pliegues de desarrollo se usaron para la selección de checkpoints y la puntuación. Estos números no son resultados de una prueba independiente.

## Resultados experimentales verificados

Recalculados a partir de 1,080 filas de estudiantes, 180 filas de profesores y 210 registros de tiempo mediante [`scripts/verify_results.py`](scripts/verify_results.py). La reducción de MAE es el MAE directo menos el MAE destilado. Los valores positivos favorecen la destilación.

| Family | Teacher MAE | Direct MAE | Distilled MAE | MAE reduction | Distilled CPU median |
|---|---:|---:|---:|---:|---:|
| GRU | 18.268° | 18.372° | **18.155°** | +0.217° | 0.317 ms |
| MLP | 18.576° | 18.375° | 18.267° | +0.108° | 0.028 ms |
| Transformer | 18.632° | 18.763° | 18.401° | **+0.362°** | 0.139 ms |
| LSTM | 19.154° | 18.835° | 18.669° | +0.166° | 0.119 ms |
| TCN | 19.215° | 18.522° | 18.529° | −0.007° | 0.206 ms |
| CNN1D | 19.823° | 19.808° | 19.680° | +0.128° | 0.064 ms |

Cinco familias mejoraron en promedio. TCN empeoró ligeramente. GRU tuvo el MAE destilado más bajo. Transformer tuvo la mayor ganancia emparejada.

| Family | Direct → distilled RMSE | Individual 95% CI | Bonferroni 95% CI | People improved | Teacher / distilled params | Teacher → distilled speedup |
|---|---:|---:|---:|---:|---:|---:|
| GRU | 23.478° → 23.228° | [+0.045, +0.382] | [−0.018, +0.442] | 20/30 | 153,729 / 2,761 | 2.59× |
| MLP | 23.563° → 23.491° | [−0.102, +0.309] | [−0.172, +0.379] | 17/30 | 97,793 / 8,641 | 1.09× |
| Transformer | 24.053° → 23.597° | [+0.121, +0.602] | **[+0.030, +0.692]** | 23/30 | 269,441 / 9,665 | 2.29× |
| LSTM | 23.968° → 23.830° | [−0.007, +0.315] | [−0.071, +0.356] | 23/30 | 204,929 / 3,673 | 2.67× |
| TCN | 23.776° → 23.792° | [−0.168, +0.157] | [−0.215, +0.220] | 13/30 | 154,369 / 3,169 | 3.97× |
| CNN1D | 25.070° → 24.879° | [−0.160, +0.381] | [−0.257, +0.449] | 18/30 | 45,121 / 1,161 | 1.26× |

Los intervalos son bootstrap a nivel de persona tras promediar los tres seeds del estudiante, condicionados a profesores fijos y a los pliegues de desarrollo. Tras la corrección de Bonferroni entre seis familias, solo el intervalo de Transformer excluye el cero.

Los tiempos de CPU corresponden solo a pasadas hacia adelante del modelo: 4 threads, float32, batch 1, 30 de calentamiento + 200 repeticiones medidas. Los valores informados son la mediana de las medianas por checkpoint. Se excluyen la adquisición del sensor y la extracción de características. La aceleración de 1.09–3.97× es el efecto de tamaño profesor frente a estudiante. La destilación se puntúa frente al estudiante directo del mismo tamaño.

![Error de ángulo, efecto de destilación emparejado y tiempo de inferencia en CPU para seis familias](results/six-family/six_family_comparison.png)

MAE/RMSE completos, intervalos, tiempos y costes de la etapa de entrenamiento: [results/six-family/README.md](results/six-family/README.md).

## Inicio rápido / reproducibilidad

Clon público: recalcular las tablas archivadas. No se requieren matrices de características ni checkpoints.

```sh
python -m pip install numpy==2.3.5
python scripts/verify_results.py
python -m unittest discover -s scripts -p test_holdout.py -v
```

Línea de verificación esperada:

```text
Verified six families: 1,080 student and 180 teacher metric rows, paired intervals, and 210 timing logs.
```

CI ejecuta los mismos comandos en Python 3.12. El entorno de entrenamiento original fue Windows, Python 3.14.7, PyTorch 2.14.0+cpu, NumPy 2.5.3 ([environment_versions.json](semg_distillation_study/environment_versions.json)).

El reentrenamiento requiere el archivo local `SEMG_SIX_FAMILY_FULL.zip` (SHA-256 `9ac6424b4798c5a22e4df997d5a155fd34430e92c2e35ec2e3c914612e4fb8e4`). Tras descomprimirlo, ejecute esto desde la carpeta `semg_distillation_study` de ese archivo:

```sh
python -B run_six_family.py
python -B audit_six_family.py
python -B report_six_family.py
python -B verify_six_family_examples.py
```

La comprobación de solapamiento de ID de retención solo aplica a cohortes que reutilizan los mismos ID numéricos del estudio. Mantenga el archivo de ID fuera del repositorio:

```sh
python scripts/check_holdout.py ../candidate_ids.txt --expected 10
```

Use `--expected 20` para una cohorte de 20 personas. Esto comprueba solo el solapamiento de ID.

Detalles, hashes de archivo y pasos restantes de la prueba independiente: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Estructura del repositorio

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

## Estudios separados

Las tablas de esta página usan Mechtenberg et al. (2023) y CV de desarrollo a nivel de participante. El [estudio Toro](2026-12-04/README.md) y [`toro_elbow_angle_kci/`](toro_elbow_angle_kci/README.md) usan un conjunto de datos, canales y protocolo de evaluación distintos. Esos errores corresponden a sus propios informes.

## Datos

Las características de desarrollo proceden de los registros públicos de Mechtenberg, Grimmelsmann, Meyer, and Schneider (2023): [doi:10.57720/2290](https://doi.org/10.57720/2290). El conjunto de datos se publica bajo CC BY 4.0. No hay un archivo de licencia de software en el repositorio.

## Cita

Si usa la comparación archivada, cite este repositorio y el conjunto de datos de origen:

```text
Mechtenberg M, Grimmelsmann N, Meyer HG, Schneider A.
Surface Electromyographic Recordings of the Biceps and Triceps Brachii
for Various Postures, Motion Velocities and Load Conditions.
FH Bielefeld; 2023. doi:10.57720/2290
```
