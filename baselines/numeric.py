"""Baselines on the numeric/tabular data only. Usage: python numeric.py {lr,xgb} [nomd]   (nomd = drop the MD column)"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common

NUM = ["age", "md"]
CAT = ["gender", "race", "ethnicity", "language", "maritalstatus"]


def features(df, cols=None, nomd=False):
    num = [c for c in NUM if not (nomd and c == "md")]
    X = pd.concat([df[num], pd.get_dummies(df[CAT]).astype(float)], axis=1)
    return X if cols is None else X.reindex(columns=cols, fill_value=0.0)


def main(kind, nomd):
    tr, te = common.load_table("training"), common.load_table("testing")
    tr_i, va_i = common.split_80_20(tr)
    Xtr_all = features(tr, nomd=nomd)
    Xte = features(te, Xtr_all.columns, nomd)
    y = (tr["glaucoma"] == "yes").astype(int).values
    yte = (te["glaucoma"] == "yes").astype(int).values
    Xtr, Xva = Xtr_all.iloc[tr_i], Xtr_all.iloc[va_i]
    if kind == "lr":
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, y[tr_i])
    else:
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                              eval_metric="auc", early_stopping_rounds=30, random_state=0)
        m.fit(Xtr, y[tr_i], eval_set=[(Xva, y[va_i])], verbose=False)
    common.save_run(f"numeric_{kind}" + ("_nomd" if nomd else ""), y[va_i], m.predict_proba(Xva)[:, 1], yte, m.predict_proba(Xte)[:, 1],
                    te["race"].values)


if __name__ == "__main__":
    main(sys.argv[1], "nomd" in sys.argv[2:])
