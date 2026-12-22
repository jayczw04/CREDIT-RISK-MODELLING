import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


## step 1: keep variables with IV >= min_iv
def select_by_iv(iv_summary, min_iv = 0.02):
    return iv_summary.loc[iv_summary["iv"] >= min_iv, "variable"].tolist()


## step 2: among highly correlated pairs, keep the one with higher IV
def drop_correlated(X_woe, iv_summary, threshold = 0.7):
    iv = iv_summary.set_index("variable")["iv"]
    ordered = sorted(X_woe.columns, key=lambda c: -iv[c])
    corr = X_woe[ordered].corr().abs()
    keep, dropped = [], []
    for col in ordered:
        clash = [k for k in keep if corr.loc[col, k] > threshold]
        if clash:
            dropped.append((col, clash[0], round(corr.loc[col, clash[0]], 2)))
        else:
            keep.append(col)
    return keep, pd.DataFrame(dropped, columns=["dropped", "kept_instead", "corr"])


## step 3: fit logistic regression, drop variables whose sign is wrong, refit
## (with WoE = ln(%good/%bad), every coefficient should be NEGATIVE when predicting default)
def fit_scorecard(X_woe, y, features):
    features = list(features)
    removed = []
    while True:
        model = LogisticRegression(C=1e6, max_iter=1000).fit(X_woe[features], y)
        coefs = pd.Series(model.coef_[0], index=features)
        wrong = coefs[coefs > 0]
        if wrong.empty:
            break
        worst = wrong.idxmax()
        removed.append(worst)
        features.remove(worst)
    return model, features, coefs.sort_values(), removed


## step 4: PD → points (base 600 points = 50:1 good:bad odds, +20 points doubles the odds)
def pd_to_score(pd_pred, base_score = 600, base_odds = 50, pdo = 20):
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    odds_good = (1 - pd_pred) / pd_pred
    return offset + factor * np.log(odds_good)