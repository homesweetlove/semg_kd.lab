| protocol | model | RMSE | MAE | R2 | within10 | within15 | exact7 |
|---|---|---|---|---|---|---|---|
| within | mlp_ctx0 | 10.008±1.503 | 7.007±1.068 | 0.847±0.045 | 0.770±0.049 | 0.883±0.031 | 0.623±0.047 |
| within | mlp_ctx2 | 9.687±1.437 | 6.874±0.996 | 0.857±0.041 | 0.771±0.054 | 0.887±0.042 | 0.622±0.042 |
| within | ridge_ctx0 | 11.135±1.671 | 8.529±1.235 | 0.811±0.054 | 0.686±0.060 | 0.845±0.051 | 0.575±0.053 |
| cross | mlp_ctx0 | 8.436±1.439 | 6.152±1.313 | 0.891±0.038 | 0.804±0.075 | 0.910±0.040 | 0.654±0.081 |
| cross | mlp_ctx2 | 7.589±1.519 | 5.600±1.243 | 0.911±0.034 | 0.836±0.066 | 0.935±0.034 | 0.675±0.073 |

RMSE by load (mean over subjects):
| protocol | model | 0 g | 1360 g (3 lb) | 2270 g (5 lb) |
|---|---|---|---|---|
| within | mlp_ctx0 | 11.28 | 8.67 | 9.44 |
| within | mlp_ctx2 | 10.26 | 8.81 | 9.59 |
| within | ridge_ctx0 | 11.95 | 10.10 | 10.91 |
| cross | mlp_ctx0 | 8.80 | 7.99 | 8.22 |
| cross | mlp_ctx2 | 7.51 | 7.16 | 7.85 |

Paired exact Wilcoxon on subject RMSE (10 subjects):
- within vs cross, ctx2: mean diff +2.10 deg, within better in 0/10, p=0.002
- ctx2 vs ctx0 within-subject: mean diff -0.32 deg, ctx2 better in 8/10, p=0.064
- ctx2 vs ctx0 cross-subject: mean diff -0.85 deg, ctx2 better in 7/10, p=0.027
