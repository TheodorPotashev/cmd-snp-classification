"""Классические модели: логистическая регрессия, SVM (linear, RBF), случайный лес.

Запуск:  python classic_models.py            (все модели)
         python classic_models.py svm_rbf    (одна модель)
Для каждой пары (модель, набор признаков) результаты каждого из 25 фолдов
сохраняются в results_<модель>.csv; общий файл results_classic.csv собирается из них.
"""
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, balanced_accuracy_score
from data_prep import load_data, get_splits

warnings.filterwarnings("ignore")

# Модель + сетка гиперпараметров (подбор внутри обучающей части фолда)
# Пропуски заполняются медианой и масштабирование считается только по train (внутри Pipeline)
def make_model(name):
    steps = [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
    if name == "logreg":
        clf = LogisticRegression(max_iter=2000)
        grid = {"clf__C": [0.01, 0.1, 1, 10, 100]}
    elif name == "svm_linear":
        clf = SVC(kernel="linear")
        grid = {"clf__C": [0.01, 0.1, 1, 10]}
    elif name == "svm_rbf":
        clf = SVC(kernel="rbf")
        grid = {"clf__C": [0.1, 1, 10, 100], "clf__gamma": [0.001, 0.01, 0.1, 1]}
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=200, random_state=42)
        grid = {"clf__max_depth": [3, 6, None], "clf__min_samples_leaf": [1, 5]}
        steps = steps[:1]  # лесу масштабирование не нужно
    else:
        raise ValueError(name)
    pipe = Pipeline(steps + [("clf", clf)])
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)  # внутренний CV
    return GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=1)


def score_of(model, X):
    """Непрерывная оценка класса 1 для ROC-AUC."""
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def run(name):
    rows = []
    for fs in ["A", "B", "C"]:
        X, y = load_data(fs)
        for i, (tr, te) in enumerate(get_splits(y)):
            gs = make_model(name)
            gs.fit(X.iloc[tr], y.iloc[tr])           # подбор параметров только на train
            pred = gs.predict(X.iloc[te])
            rows.append({
                "model": name, "feature_set": fs, "repeat": i // 5, "fold": i % 5,
                "roc_auc": roc_auc_score(y.iloc[te], score_of(gs, X.iloc[te])),
                "f1": f1_score(y.iloc[te], pred),
                "accuracy": accuracy_score(y.iloc[te], pred),
                "balanced_accuracy": balanced_accuracy_score(y.iloc[te], pred),
            })
        print(name, fs, "готово: AUC =", round(np.mean([r["roc_auc"] for r in rows if r["feature_set"] == fs]), 3), flush=True)
    pd.DataFrame(rows).to_csv(f"results_{name}.csv", index=False)


if __name__ == "__main__":
    models = sys.argv[1:] or ["logreg", "svm_linear", "svm_rbf", "rf"]
    for m in models:
        run(m)
