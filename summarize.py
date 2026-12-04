"""Склеиваем results_*.csv в results_classic.csv и строим итоговую таблицу."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

names = ["logreg", "svm_linear", "svm_rbf", "rf"]
res = pd.concat([pd.read_csv(f"results_{n}.csv") for n in names], ignore_index=True)
res.to_csv("results_classic.csv", index=False)
assert len(res) == 4 * 3 * 25

metrics = ["roc_auc", "f1", "accuracy", "balanced_accuracy"]
g = res.groupby(["model", "feature_set"])[metrics].agg(["mean", "std"])
# итог: ROC-AUC (среднее ± std по 25 фолдам)
auc = res.groupby(["model", "feature_set"])["roc_auc"].agg(["mean", "std"])
tab = auc.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1).unstack("feature_set").reindex(names)
tab.to_csv("summary_roc_auc.csv")
print("ROC-AUC (среднее ± std, 25 фолдов):\n", tab.to_string())

# полная таблица по всем метрикам
full = pd.DataFrame({m: g[m]["mean"].round(3).astype(str) + " ± " + g[m]["std"].round(3).astype(str) for m in metrics})
full.to_csv("summary_all_metrics.csv")
print("\nВсе метрики:\n", full.to_string())

# график
m = auc["mean"].unstack().reindex(names); s = auc["std"].unstack().reindex(names)
ax = m.plot.bar(yerr=s, capsize=3, figsize=(8, 4.5), rot=0)
ax.axhline(0.5, color="gray", ls="--", lw=1); ax.set_ylabel("ROC-AUC"); ax.set_ylim(0.4, 1.05)
ax.set_title("Классические модели: ROC-AUC по наборам признаков"); ax.legend(title="набор")
plt.tight_layout(); plt.savefig("plots/5_roc_auc_summary.png", dpi=150)
