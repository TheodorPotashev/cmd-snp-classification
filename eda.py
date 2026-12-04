"""Разведочный анализ: графики сохраняются в папку plots/."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from data_prep import load_data, _read_clean, _find

os.makedirs("plots", exist_ok=True)
X, y = load_data("C")
df = X.copy()
df["Condition"] = y
bf = _find(df, "BF%")
colors = {0: "tab:green", 1: "tab:red"}
names = {0: "здоровые", 1: "больные"}

# 1. Баланс классов
fig, ax = plt.subplots(figsize=(4, 4))
cnt = y.value_counts().sort_index()
ax.bar([names[i] for i in cnt.index], cnt.values, color=[colors[i] for i in cnt.index])
for i, v in enumerate(cnt.values):
    ax.text(i, v + 3, str(v), ha="center")
ax.set_title("Баланс классов (Россия, 547 чел.)")
plt.tight_layout(); plt.savefig("plots/1_class_balance.png", dpi=150); plt.close()

# 2. Age, BMI, BF%: гистограммы + границы здоровых
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col, title in zip(axes, ["Age", "BMI", bf], ["Возраст, лет", "ИМТ (BMI)", "Доля жира BF%"]):
    edges = np.histogram_bin_edges(df[col].dropna(), bins=25)  # одинаковые корзины для обоих классов
    for c in (0, 1):
        ax.hist(df.loc[df.Condition == c, col].dropna(), bins=edges, alpha=0.6,
                color=colors[c], label=names[c])
    ax.set_title(title); ax.legend()
plt.suptitle("У здоровых BMI и BF% зажаты в узкий диапазон (подбор по критериям)")
plt.tight_layout(); plt.savefig("plots/2_age_bmi_bf.png", dpi=150); plt.close()

# 3. Боксплоты тех же признаков
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, col in zip(axes, ["Age", "BMI", bf]):
    data = [df.loc[df.Condition == c, col].dropna() for c in (0, 1)]
    bp = ax.boxplot(data, patch_artist=True)
    ax.set_xticklabels([names[0], names[1]])
    for patch, c in zip(bp["boxes"], (0, 1)):
        patch.set_facecolor(colors[c]); patch.set_alpha(0.6)
    ax.set_title(col)
plt.tight_layout(); plt.savefig("plots/3_boxplots.png", dpi=150); plt.close()

# 4. Частоты генотипов по классам (0/1/2 = число минорных аллелей)
snps = [c for c in X.columns if "rs" in c]
fig, axes = plt.subplots(3, 3, figsize=(13, 10))
for ax, s in zip(axes.ravel(), snps):
    ct = pd.crosstab(df[s], df.Condition, normalize="columns") * 100
    ct = ct.reindex([0, 1, 2]).fillna(0)
    ct.columns = [names[c] for c in ct.columns]
    ct.plot.bar(ax=ax, color=[colors[0], colors[1]], rot=0, legend=False)
    ax.set_title(s, fontsize=9); ax.set_xlabel("минорных аллелей"); ax.set_ylabel("%")
axes[0, 0].legend()
plt.suptitle("Частоты генотипов (% внутри класса)")
plt.tight_layout(); plt.savefig("plots/4_genotypes.png", dpi=150); plt.close()

# Числа для текста
print(df.groupby("Condition")[["Age", "BMI", bf]].agg(["min", "mean", "max"]).round(1).T)
print("\nМужчин/женщин (0 = муж):", df.groupby("Condition")["Sex"].value_counts().unstack().to_dict())
