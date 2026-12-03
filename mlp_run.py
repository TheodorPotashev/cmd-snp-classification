# mlp_run.py — прогон MLP по общему протоколу (3 набора x 25 фолдов)
# Запуск: python mlp_run.py          (полный прогон, несколько минут)
#         python mlp_run.py --no-ablation   (только основной прогон)
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, balanced_accuracy_score

from data_prep import load_data, get_splits   # общие функции команды
from mlp_model import fit_predict

BASE = dict(hidden=(32, 16), dropout=0.3, wd=1e-2)   # задано заранее, после прогона не подгоняем
N_SEEDS = 3                                          # усредняем вероятности по 3 инициализациям


def run_config(X, y, splits, cfg, n_seeds):
    """Возвращает список словарей: метрики на тесте + AUC на обучающей части для каждого фолда."""
    rows = []
    for i, (tr, te) in enumerate(splits):
        p_te, p_tr = [], []
        for seed in range(n_seeds):
            a, b = fit_predict(X.iloc[tr], y.iloc[tr], X.iloc[te], seed=seed, **cfg)
            p_te.append(a); p_tr.append(b)
        p_te, p_tr = np.mean(p_te, axis=0), np.mean(p_tr, axis=0)
        yt = y.iloc[te].values
        pred = (p_te >= 0.5).astype(int)
        rows.append(dict(repeat=i // 5, fold=i % 5,
                         roc_auc=roc_auc_score(yt, p_te),
                         f1=f1_score(yt, pred),
                         accuracy=accuracy_score(yt, pred),
                         balanced_accuracy=balanced_accuracy_score(yt, pred),
                         train_auc=roc_auc_score(y.iloc[tr].values, p_tr)))
    return rows


def main(ablation=True):
    data = {fs: load_data(fs) for fs in "ABC"}
    out = []
    # ---------- основной прогон ----------
    for fs in "ABC":
        X, y = data[fs]
        splits = get_splits(y)
        for r in run_config(X, y, splits, BASE, N_SEEDS):
            out.append(dict(model="mlp", feature_set=fs, **r))
        print("готов набор", fs, flush=True)
    res = pd.DataFrame(out)
    cols = ["model", "feature_set", "repeat", "fold",
            "roc_auc", "f1", "accuracy", "balanced_accuracy"]
    res[cols].to_csv("results_mlp.csv", index=False)       # файл для общего сравнения
    res[["feature_set", "repeat", "fold", "roc_auc", "train_auc"]].to_csv(
        "results_mlp_overfit.csv", index=False)            # диагностика переобучения

    lines = ["=== MLP (hidden=%s, dropout=%s, wd=%s, %d инициализации) ===" %
             (BASE["hidden"], BASE["dropout"], BASE["wd"], N_SEEDS)]
    g = res.groupby("feature_set")
    for m in ["roc_auc", "f1", "accuracy", "balanced_accuracy"]:
        s = g[m].agg(["mean", "std"]).round(3)
        lines.append(m + ": " + "; ".join(f"{k}: {r['mean']:.3f}±{r['std']:.3f}" for k, r in s.iterrows()))
    lines.append("Переобучение (AUC train / AUC test / разница):")
    for fs, d in g:
        lines.append(f"  {fs}: {d.train_auc.mean():.3f} / {d.roc_auc.mean():.3f} / {d.train_auc.mean() - d.roc_auc.mean():.3f}")

    # ---------- анализ гиперпараметров (по одному за раз, 1 инициализация) ----------
    if ablation:
        grid = {"hidden": [(16,), (32, 16), (64, 32)],
                "dropout": [0.0, 0.3, 0.5],
                "wd": [0.0, 1e-3, 1e-2, 1e-1]}
        ab = []
        for fs in "ABC":
            X, y = data[fs]
            splits = get_splits(y)
            for name, values in grid.items():
                for v in values:
                    cfg = dict(BASE); cfg[name] = v
                    rows = run_config(X, y, splits, cfg, 1)
                    ab.append(dict(feature_set=fs, param=name, value=str(v),
                                   auc=np.mean([r["roc_auc"] for r in rows]),
                                   train_auc=np.mean([r["train_auc"] for r in rows])))
            print("ablation готов, набор", fs, flush=True)
        ab = pd.DataFrame(ab)
        ab.to_csv("ablation_mlp.csv", index=False)
        lines.append("Гиперпараметры: средний test AUC, размах (макс - мин) по значениям параметра:")
        for fs in "ABC":
            d = ab[ab.feature_set == fs]
            sp = {p: d[d.param == p].auc.max() - d[d.param == p].auc.min() for p in grid}
            lines.append(f"  {fs}: " + ", ".join(f"{p} {v:.3f}" for p, v in sp.items()))
        lines.append(ab.round(3).to_string(index=False))

    text = "\n".join(lines)
    open("summary_mlp.txt", "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main(ablation="--no-ablation" not in sys.argv)
