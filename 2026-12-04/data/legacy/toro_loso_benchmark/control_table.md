| setting | RMSE | MAE | R2 | within10 | within15 |
|---|---|---|---|---|---|
| cross (ref, early-stop on other subject) | 7.589±1.519 | 5.600±1.243 | 0.911±0.034 | 0.836±0.066 | 0.935±0.034 |
| control: cross, early-stop on target tail | 7.493±1.790 | 5.523±1.424 | 0.912±0.042 | 0.842±0.077 | 0.933±0.046 |
| mixed_k1 (+ target train files) | 7.018±1.352 | 5.184±1.101 | 0.924±0.029 | 0.859±0.064 | 0.950±0.027 |
| mixed_selected | 6.796±1.307 | 5.022±1.016 | 0.929±0.026 | 0.869±0.058 | 0.955±0.026 |

Paired exact Wilcoxon on subject RMSE (10 subjects):
- control vs cross (ref): mean diff -0.10 deg, control better in 7/10, p=0.322
- control vs mixed_k1: mean diff +0.48 deg, control better in 3/10, p=0.064
- control vs mixed_selected: mean diff +0.70 deg, control better in 1/10, p=0.010
