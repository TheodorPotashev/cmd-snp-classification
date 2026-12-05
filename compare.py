"""Сводим результаты всех моделей в одну таблицу и один график.

Читает results_classic.csv, mlp_results.csv и results_transformer.csv
(у всех одинаковые столбцы: model, feature_set, repeat, fold, roc_auc, f1, accuracy, balanced_accuracy).

Запуск из папки репозитория:  python compare.py
Создаёт: compare_roc_auc.csv, compare_all_metrics.csv, compare_vs_transformer.csv, compare_roc_auc.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DIR = Path(__file__).resolve().parent
FILES = ["results_classic.csv", "mlp_results.csv", "results_transformer.csv"]
ORDER = ["logreg", "svm_linear", "svm_rbf", "rf", "mlp", "transformer"]
METRICS = ["roc_auc", "f1", "accuracy", "balanced_accuracy"]

# 1. читаем и склеиваем
res = pd.concat([pd.read_csv(DIR / f) for f in FILES], ignore_index=True)
names = [m for m in ORDER if m in set(res["model"])]
print("Число фолдов у каждой пары (модель, набор), должно быть 25:")
print(res.groupby(["model", "feature_set"]).size().unstack().reindex(names).to_string(), "\n")

# 2. ROC-AUC: среднее ± std по фолдам
auc = res.groupby(["model", "feature_set"])["roc_auc"].agg(["mean", "std"])
table = auc.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1)
table = table.unstack("feature_set").reindex(names)
table.to_csv(DIR / "compare_roc_auc.csv")
print("ROC-AUC (среднее ± std по фолдам):")
print(table.to_string(), "\n")

# 3. все метрики
g = res.groupby(["model", "feature_set"])[METRICS].agg(["mean", "std"])
full = pd.DataFrame({m: g[m]["mean"].round(3).astype(str) + " ± " + g[m]["std"].round(3).astype(str)
                     for m in METRICS})
full = full.reindex(names, level="model")
full.to_csv(DIR / "compare_all_metrics.csv")

# 4. разница с трансформером на одних и тех же фолдах (парное сравнение)
keys = ["feature_set", "repeat", "fold"]
tr = res[res["model"] == "transformer"][keys + ["roc_auc"]].rename(columns={"roc_auc": "auc_tr"})
rows = []
for m in names:
    if m == "transformer":
        continue
    one = res[res["model"] == m][keys + ["roc_auc"]].merge(tr, on=keys)
    one["diff"] = one["auc_tr"] - one["roc_auc"]       # > 0: трансформер лучше
    for fs, d in one.groupby("feature_set")["diff"]:
        rows.append({"model": m, "feature_set": fs, "mean_diff": round(d.mean(), 3),
                     "std_diff": round(d.std(), 3), "transformer_wins": f"{(d > 0).sum()}/{len(d)}"})
vs = pd.DataFrame(rows)
vs.to_csv(DIR / "compare_vs_transformer.csv", index=False)
print("Трансформер минус модель, ROC-AUC на одинаковых фолдах (> 0: трансформер лучше):")
print(vs.to_string(index=False), "\n")

# 5. график
m_ = auc["mean"].unstack().reindex(names)
s_ = auc["std"].unstack().reindex(names)
ax = m_.plot.bar(yerr=s_, capsize=3, figsize=(10, 5), rot=0)
ax.axhline(0.5, color="gray", ls="--", lw=1)
ax.set_ylabel("ROC-AUC")
ax.set_ylim(0.4, 1.05)
ax.set_title("Все модели: ROC-AUC по наборам признаков")
ax.legend(title="набор")
plt.tight_layout()
plt.savefig(DIR / "compare_roc_auc.png", dpi=150)
print("файлы сохранены в", DIR)
