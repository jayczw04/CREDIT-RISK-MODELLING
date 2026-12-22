import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


## AUC, Gini and KS for any risk score (higher score = riskier)
def risk_metrics(y, score):
    auc = roc_auc_score(y, score)
    fpr, tpr, _ = roc_curve(y, score)
    return {"AUC": auc, "Gini": 2 * auc - 1, "KS": np.max(tpr - fpr)}


## compare several scores side by side
def compare(y, scores):
    return pd.DataFrame({name: risk_metrics(y, s) for name, s in scores.items()}).T.round(3)


## ROC curves on one chart
def plot_roc(y, scores, title, save_path = None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, label=f"{name} (Gini {2 * roc_auc_score(y, s) - 1:.2f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Random (Gini 0)")
    ax.set_xlabel("Share of good loans flagged (false positive rate)")
    ax.set_ylabel("Share of bad loans caught (true positive rate)")
    ax.set_title(title, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


## calibration: predicted vs actual default rate by decile
def calibration_table(y, pd_pred, q = 10):
    df = pd.DataFrame({"y": np.asarray(y), "pd": np.asarray(pd_pred)})
    df["decile"] = pd.qcut(df["pd"], q=q, labels=False, duplicates="drop") + 1
    return df.groupby("decile").agg(loans=("y", "size"), predicted=("pd", "mean"), actual=("y", "mean")).round(3)