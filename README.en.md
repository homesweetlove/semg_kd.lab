# Estimating elbow angle from surface EMG

[Full README](README.md) · [한국어](README.ko.md) · [Results](results/six-family/comparison.csv) · [Reproduction notes](docs/REPRODUCIBILITY.md) · [Automated checks](https://github.com/homesweetlove/semg_kd.lab/actions/workflows/verify-results.yml) · [Interactive model comparison](https://homesweetlove.github.io/work.html#semg)

Does a compact model estimate elbow angle more accurately when trained with predictions from a larger model of the same family? Each comparison keeps the student architecture fixed and varies how it is trained.

## Development results

The study used [public data from Mechtenberg et al. (2023)](https://www.hsbi.de/publikationsserver/record/2290). Five participant-level folds each held out six of 30 participants and used the other 24 for training. Each student ran with three seeds. The distillation weight was 0.5. Of 180 student conditions, 90 were trained for this comparison and 90 were verified and reused from earlier runs with the same protocol.

| Family | Teacher MAE | Direct MAE | Distilled MAE | MAE reduction | Distilled CPU median |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRU | 18.268° | 18.372° | 18.155° | +0.217° | 0.317 ms |
| MLP | 18.576° | 18.375° | 18.267° | +0.108° | 0.028 ms |
| Transformer | 18.632° | 18.763° | 18.401° | +0.362° | 0.139 ms |
| LSTM | 19.154° | 18.835° | 18.669° | +0.166° | 0.119 ms |
| TCN | 19.215° | 18.522° | 18.529° | -0.007° | 0.206 ms |
| CNN1D | 19.823° | 19.808° | 19.680° | +0.128° | 0.064 ms |

MAE reduction is direct minus distilled error. Five families improved on average. TCN got slightly worse. GRU had the lowest distilled MAE. Only the Transformer's adjusted interval for improvement excluded zero (+0.030° to +0.692° across six comparisons).

**Scope.** The same development folds were used for checkpoint selection and scoring. Independent participant testing is pending. The CPU times cover model inference only. The 1.1–4.0× speedup over teachers reflects model size. Sensor acquisition and feature extraction are excluded.

![Error, paired differences and CPU inference times by model family](results/six-family/six_family_comparison.png)

## Check the archived numbers

From the repository root, run the following in a Python 3.12 environment.

```sh
python -m pip install numpy==2.3.5
python scripts/verify_results.py
```

This recomputes the summaries and paired intervals from 1,080 student rows, 180 teacher rows and 210 timing logs. The [full training protocol](results/six-family/protocol.json) and [code](semg_distillation_study/) are available. Retraining also requires feature arrays and checkpoints from a separate local archive. Its filenames and checksums are recorded in the [reproduction guide](docs/REPRODUCIBILITY.md).

The [Toro study](2026-12-04/README.md) uses a different dataset and evaluation protocol. Its errors cannot be compared directly with the table above.

For cohorts using the same numeric study IDs, run `python scripts/check_holdout.py ../candidate_ids.txt --expected 10` with one ID per line outside the repository. Set the expected count to the planned cohort size. This checks ID overlap only. It cannot establish independence across datasets or replace evaluation.
