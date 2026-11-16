"""Collect _runs/*.json into results.md (tables only)."""
import json
import os

import common

ROWS = [("Numeric data", [("Logistic Regression (with MD)", "numeric_lr"), ("XGBoost (with MD)", "numeric_xgb"),
                         ("Logistic Regression (without MD)", "numeric_lr_nomd"), ("XGBoost (without MD)", "numeric_xgb_nomd")]),
        ("SLO images", [("ResNet-18", "slo_resnet18"), ("EfficientNet-B0", "slo_efficientnet_b0")]),
        ("OCT images", [("ResNet-18", "oct_resnet18"), ("EfficientNet-B0", "oct_efficientnet_b0")]),
        ("SLO + OCT fusion", [("Probability Averaging (ResNet-18)", "avg_resnet18"),
                              ("Probability Averaging (EfficientNet-B0)", "avg_efficientnet_b0"),
                              ("Dual-Branch ResNet-18", "dual_resnet18")])]
L = ["| Input | Model | AUC | Sensitivity | Specificity | AUC Asian | AUC Black | AUC White |", "|---|---|---|---|---|---|---|---|"]
for inp, models in ROWS:
    for label, run in models:
        p = os.path.join(common.OUT, run + ".json")
        if not os.path.exists(p):
            L.append(f"| {inp} | {label} | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        r = json.load(open(p))
        L.append(f"| {inp} | {label} | {r['auc']:.3f} | {r['sensitivity']:.3f} | {r['specificity']:.3f} | "
                 f"{r['auc_asian']:.3f} | {r['auc_black']:.3f} | {r['auc_white']:.3f} |")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
