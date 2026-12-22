# Extended memorization probes

44149 training statements, 7666 distinct templates.

## Template probe, cr_test (n=6414)

| bin | n | % | Pretrained | RAG | DRC | FFT | FFT+RAG | sLoRA | Code2LoRA-Static |
|---|---|---|---|---|---|---|---|---|---|
| unseen | 1300 | 20.3 | 26.7 | 28.2 | 28.5 | 31.7 | 31.1 | 28.7 | 39.6 |
| 1-9 | 745 | 11.6 | 36.4 | 38.4 | 37.7 | 45.2 | 48.7 | 41.2 | 51.9 |
| 10-99 | 1397 | 21.8 | 46.2 | 47.9 | 49.5 | 58.3 | 62.2 | 54.7 | 67.3 |
| >=100 | 2972 | 46.3 | 56.2 | 58.2 | 60.7 | 58.4 | 61.8 | 53.8 | 75.7 |
| exact statement seen | 565 | 8.8 | 48.5 | 49.6 | 51.7 | 65.0 | 66.0 | 61.4 | 79.8 |
| exact statement unseen | 5849 | 91.2 | 45.4 | 47.4 | 48.8 | 50.1 | 53.0 | 46.1 | 62.3 |

## Template probe, ir_test (n=5222)

| bin | n | % | Pretrained | RAG | DRC | FFT | FFT+RAG | sLoRA | Code2LoRA-Static |
|---|---|---|---|---|---|---|---|---|---|
| unseen | 286 | 5.5 | 27.6 | 25.9 | 25.9 | 38.1 | 32.9 | 31.5 | 38.5 |
| 1-9 | 1201 | 23.0 | 31.4 | 33.0 | 33.5 | 44.8 | 43.8 | 39.5 | 52.1 |
| 10-99 | 1148 | 22.0 | 47.4 | 48.8 | 51.3 | 57.2 | 58.9 | 52.4 | 67.3 |
| >=100 | 2587 | 49.5 | 55.9 | 57.1 | 59.8 | 62.4 | 64.6 | 56.7 | 75.4 |
| exact statement seen | 3723 | 71.3 | 46.9 | 47.8 | 50.3 | 57.6 | 58.2 | 51.9 | 67.6 |
| exact statement unseen | 1499 | 28.7 | 46.7 | 48.6 | 49.3 | 51.5 | 53.4 | 46.7 | 62.8 |

## Nearest-training-repo similarity, cr_test (52 repos)

| tercile | repos | n | cos range | Pretrained | RAG | DRC | FFT | FFT+RAG | sLoRA | Code2LoRA-Static |
|---|---|---|---|---|---|---|---|---|---|---|
| low | 17 | 1253 | 0.912-0.941 | 45.5 | 48.4 | 48.6 | 48.3 | 50.0 | 42.6 | 59.5 |
| mid | 17 | 2217 | 0.944-0.957 | 47.3 | 50.3 | 50.2 | 54.4 | 57.5 | 51.2 | 65.8 |
| high | 18 | 2944 | 0.957-0.972 | 44.6 | 45.2 | 48.4 | 50.5 | 53.4 | 46.7 | 64.1 |

| gain | Pearson | Spearman |
|---|---|---|
| Code2LoRA-Static - Pretrained | +0.25 | +0.23 |
| Code2LoRA-Static - FFT | +0.13 | +0.15 |
| Code2LoRA-Static - FFT+RAG | +0.04 | +0.04 |

## Nearest-training-repo similarity, ood_test (92 repos)

| tercile | repos | n | cos range | sLoRA | Code2LoRA-Static | Code2LoRA-Evo |
|---|---|---|---|---|---|---|
| low | 30 | 5543 | 0.697-0.900 | 69.5 | 69.6 | 72.1 |
| mid | 31 | 5293 | 0.900-0.929 | 75.8 | 75.7 | 77.6 |
| high | 31 | 3977 | 0.930-0.968 | 71.4 | 71.0 | 72.2 |

| gain | Pearson | Spearman |
|---|---|---|
| Code2LoRA-Evo - sLoRA | -0.02 | -0.08 |
| Code2LoRA-Evo - Code2LoRA-Static | -0.02 | -0.07 |

