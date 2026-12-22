import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance


## gradient-boosted trees on raw features
def fit_challenger(X, y, seed=42):
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=500,
        max_leaf_nodes=15,
        min_samples_leaf=100,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.2,
        n_iter_no_change=30,
        categorical_features="from_dtype",
        random_state=seed,
    )
    return model.fit(X, y)


## which variables the model relies on --> how much test AUC drops when a column is shuffled
def importance(model, X, y, top=15, seed=42):
    r = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=5, random_state=seed)
    return pd.Series(r.importances_mean, index=X.columns).sort_values(ascending=False).head(top).round(4)
