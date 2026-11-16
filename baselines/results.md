| Input | Model | AUC | Sensitivity | Specificity | AUC Asian | AUC Black | AUC White |
|---|---|---|---|---|---|---|---|
| Numeric data | Logistic Regression (with MD) | 1.000 | 0.993 | 1.000 | 1.000 | 1.000 | 1.000 |
| Numeric data | XGBoost (with MD) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Numeric data | Logistic Regression (without MD) | 0.659 | 0.517 | 0.749 | 0.658 | 0.662 | 0.622 |
| Numeric data | XGBoost (without MD) | 0.662 | 0.508 | 0.742 | 0.634 | 0.687 | 0.626 |
| SLO images | ResNet-18 | 0.749 | 0.645 | 0.740 | 0.726 | 0.754 | 0.746 |
| SLO images | EfficientNet-B0 | 0.768 | 0.627 | 0.768 | 0.774 | 0.764 | 0.765 |
| OCT images | ResNet-18 | 0.760 | 0.632 | 0.762 | 0.789 | 0.778 | 0.745 |
| OCT images | EfficientNet-B0 | 0.775 | 0.577 | 0.827 | 0.794 | 0.775 | 0.765 |
| SLO + OCT fusion | Probability Averaging (ResNet-18) | 0.787 | 0.771 | 0.645 | 0.795 | 0.805 | 0.773 |
| SLO + OCT fusion | Probability Averaging (EfficientNet-B0) | 0.801 | 0.568 | 0.869 | 0.809 | 0.786 | 0.798 |
| SLO + OCT fusion | Dual-Branch ResNet-18 | 0.793 | 0.682 | 0.774 | 0.782 | 0.779 | 0.792 |
