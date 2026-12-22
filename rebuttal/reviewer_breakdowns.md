# Reviewer breakdowns

## Static-track exact match (%)

Families use dataset labels. The paper's older prefix heuristic groups some helper calls with bare assertions. Recompute composition using the same labels. Predictions are aligned by repository and target in stored order.

### cr_test

| Family | Items | Backbone | Static | Swapped |
|---|---:|---:|---:|---:|
| `assert` | 4853 | 51.35 | 66.29 | 66.47 |
| `assert_*` | 612 | 17.81 | 50.00 | 49.51 |
| `pytest.*` | 292 | 6.16 | 38.70 | 38.70 |
| `self.assert*` | 657 | 47.64 | 69.56 | 69.86 |
| `All` | 6414 | 45.71 | 63.81 | 63.94 |

### ir_test

| Family | Items | Backbone | Static | Swapped |
|---|---:|---:|---:|---:|
| `assert` | 3875 | 53.75 | 69.57 | 69.60 |
| `assert_*` | 399 | 16.29 | 52.63 | 51.88 |
| `pytest.*` | 225 | 10.22 | 49.33 | 48.89 |
| `self.assert*` | 723 | 37.90 | 61.13 | 61.55 |
| `All` | 5222 | 46.82 | 66.24 | 66.24 |

## Evolution-track reruns

Historical runs only. Static used snapshot training and its epoch 3 endpoint. Evo used its best CR validation checkpoint. Exposure differs and seed 3407 repeats. These are descriptive runs, not a controlled three-seed estimate.

| Run | Seed | Static CR | Static IR | Evo repos seen | Evo CR | Evo IR |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3407 | 55.63 | 60.58 | 160 | 59.40 | 63.92 |
| 2 | 3407 | 55.46 | 60.76 | 160 | 60.12 | 64.52 |
| 3 | 1234 | 55.47 | 60.80 | 80 | 58.70 | 63.09 |
| 4 | 5678 | 55.36 | 60.67 | 160 | 59.59 | 64.20 |
