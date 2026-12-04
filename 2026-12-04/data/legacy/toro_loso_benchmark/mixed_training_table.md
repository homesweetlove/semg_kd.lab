| setting | RMSE | MAE | R2 | within10 | within15 | exact7 |
|---|---|---|---|---|---|---|
| within (ref) | 9.687±1.437 | 6.874±0.996 | 0.857±0.041 | 0.771±0.054 | 0.887±0.042 | 0.622±0.042 |
| cross (ref) | 7.589±1.519 | 5.600±1.243 | 0.911±0.034 | 0.836±0.066 | 0.935±0.034 | 0.675±0.073 |
| mixed_k1 | 7.018±1.352 | 5.184±1.101 | 0.924±0.029 | 0.859±0.064 | 0.950±0.027 | 0.700±0.066 |
| mixed_k10 | 6.825±1.317 | 5.032±1.010 | 0.928±0.026 | 0.870±0.058 | 0.954±0.027 | 0.709±0.065 |
| mixed_selected | 6.796±1.307 | 5.022±1.016 | 0.929±0.026 | 0.869±0.058 | 0.955±0.026 | 0.707±0.066 |

RMSE by load (mean over subjects):
| setting | 0 g | 1360 g (3 lb) | 2270 g (5 lb) |
|---|---|---|---|
| within (ref) | 10.26 | 8.81 | 9.59 |
| cross (ref) | 7.51 | 7.16 | 7.85 |
| mixed_k1 | 7.22 | 6.52 | 7.03 |
| mixed_k10 | 7.15 | 6.12 | 6.90 |
| mixed_selected | 7.08 | 6.22 | 6.84 |

Paired exact Wilcoxon on subject RMSE (10 subjects), mixed_selected vs ...:
- vs within (ref): mean diff -2.89 deg, mixed better in 10/10, p=0.002
- vs cross (ref): mean diff -0.79 deg, mixed better in 10/10, p=0.002
- vs mixed_k1: mean diff -0.22 deg, mixed better in 7/10, p=0.016
- vs mixed_k10: mean diff -0.03 deg, mixed better in 1/10, p=1.000
- selected k per subject: {np.str_('toro/1'): 1, np.str_('toro/10'): 10, np.str_('toro/2'): 10, np.str_('toro/3'): 10, np.str_('toro/4'): 10, np.str_('toro/5'): 10, np.str_('toro/6'): 1, np.str_('toro/7'): 10, np.str_('toro/8'): 10, np.str_('toro/9'): 1}
