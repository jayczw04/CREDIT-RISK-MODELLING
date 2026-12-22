import numpy as np
import pandas as pd


## approval rate vs bad rate at different cut-offs (higher score = safer, approve from the top)
def cutoff_table(score, y, loan_amnt, approval_rates=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0)):
    df = pd.DataFrame({"score": np.asarray(score), "y": np.asarray(y), "amt": np.asarray(loan_amnt)})
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    total_bads = df["y"].sum()
    defaulted_amt_all = df.loc[df["y"] == 1, "amt"].sum()

    rows = []
    for a in approval_rates:
        k = int(round(a * len(df)))
        approved, declined = df.iloc[:k], df.iloc[k:]
        rows.append({
            "approval_rate": a,
            "cutoff_score": round(approved["score"].min()),
            "bad_rate_approved": approved["y"].mean(),
            "bad_rate_declined": declined["y"].mean() if len(declined) else np.nan,
            "share_of_bads_avoided": declined["y"].sum() / total_bads,
            "defaulted_amount_vs_approve_all": approved.loc[approved["y"] == 1, "amt"].sum() / defaulted_amt_all,
        })
    return pd.DataFrame(rows).round(3)


## PSI: has the score distribution shifted between two populations?
def psi(expected, actual, bins=10):
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = pd.Series(pd.cut(expected, edges)).value_counts(normalize=True, sort=False).clip(lower=1e-6)
    a = pd.Series(pd.cut(actual, edges)).value_counts(normalize=True, sort=False).clip(lower=1e-6)
    return float(((a - e) * np.log(a / e)).sum())
