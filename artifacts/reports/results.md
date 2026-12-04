| Model | Accuracy | Precision | Recall | F1 | False-positive rate | ROC-AUC | ms / example |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B (base, zero-shot) | 0.670 | 0.629 | 0.947 | 0.756 | 0.652 | 0.817 | 66.76 |
| Qwen2.5-1.5B + QLoRA (ours) | 0.845 | 0.821 | 0.911 | 0.863 | 0.232 | 0.931 | 74.04 |

Test examples: 1914. Positive class = unsafe. Threshold = 0.5.

- **Qwen2.5-1.5B (base, zero-shot)** confusion matrix: TP=975 FP=576 TN=308 FN=55
- **Qwen2.5-1.5B + QLoRA (ours)** confusion matrix: TP=938 FP=205 TN=679 FN=92
