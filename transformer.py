"""Часть 3: трансформер для табличных данных (в стиле FT-Transformer).

Каждый признак превращается в токен, в начало добавляется токен [CLS],
по нему в конце предсказываем класс (болен / здоров).

Запуск из папки проекта:
    python src/transformer.py            # полный прогон: наборы A, B, C, 25 фолдов, 3 инициализации
    python src/transformer.py --quick    # быстрая проверка: 5 фолдов, 1 инициализация
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

from data_prep import get_splits, load_data

RESULTS_DIR = Path(__file__).resolve().parent

# ---- настройки модели (маленькая, потому что данных мало) ----
D_MODEL = 32
N_LAYERS = 2
N_HEADS = 2
DROPOUT = 0.2
LR = 1e-3
WEIGHT_DECAY = 1e-2
BATCH_SIZE = 64
MAX_EPOCHS = 100
PATIENCE = 15          # ранняя остановка: сколько эпох ждём улучшения на валидации
N_SEEDS = 3

# категориальные признаки: SNP (0/1/2) и пол (0/1), остальное числовое
def is_cat(col):
    return "rs" in col or col == "Sex"


# ---------------------------------------------------------------------------
# Модель
# ---------------------------------------------------------------------------
class Tokenizer(nn.Module):
    """Превращает признаки в токены размера d."""

    def __init__(self, n_cat, n_num, d):
        super().__init__()
        self.value_emb = nn.Embedding(3, d)                      # какое значение (0/1/2)
        self.cat_feature_emb = nn.Parameter(torch.randn(n_cat, d) * 0.1)  # какой это SNP
        self.num_weight = nn.Parameter(torch.randn(n_num, d) * 0.1)       # число * вектор
        self.num_bias = nn.Parameter(torch.randn(n_num, d) * 0.1)         # + вектор признака

    def forward(self, x_cat, x_num):
        cat_tokens = self.value_emb(x_cat) + self.cat_feature_emb          # (B, n_cat, d)
        num_tokens = x_num[:, :, None] * self.num_weight + self.num_bias   # (B, n_num, d)
        return torch.cat([cat_tokens, num_tokens], dim=1)


class Block(nn.Module):
    """Один слой энкодера: внимание + маленькая сеть, с нормализацией перед ними."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, need_attn=False):
        h = self.norm1(x)
        a, w = self.attn(h, h, h, need_weights=need_attn, average_attn_weights=True)
        x = x + self.drop(a)
        x = x + self.drop(self.ff(self.norm2(x)))
        return x, w


class TabTransformer(nn.Module):
    def __init__(self, n_cat, n_num, d=D_MODEL, layers=N_LAYERS, heads=N_HEADS, dropout=DROPOUT):
        super().__init__()
        self.tokenizer = Tokenizer(n_cat, n_num, d)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.1)
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, x_cat, x_num, need_attn=False):
        tokens = self.tokenizer(x_cat, x_num)
        x = torch.cat([self.cls.expand(len(tokens), -1, -1), tokens], dim=1)
        attn = None
        for block in self.blocks:
            x, attn = block(x, need_attn)
        logit = self.head(x[:, 0]).squeeze(-1)    # предсказание по токену [CLS]
        if need_attn:
            return logit, attn[:, 0, 1:]          # внимание [CLS] к признакам (последний слой)
        return logit


# ---------------------------------------------------------------------------
# Подготовка данных (всё считается только по обучающей части!)
# ---------------------------------------------------------------------------
def make_prep(X_train):
    cat_cols = [c for c in X_train.columns if is_cat(c)]
    num_cols = [c for c in X_train.columns if not is_cat(c)]
    med = X_train[num_cols].median()
    filled = X_train[num_cols].fillna(med)
    return {"cat_cols": cat_cols, "num_cols": num_cols,
            "med": med, "mean": filled.mean(), "std": filled.std().replace(0, 1)}


def to_tensors(X, prep):
    x_cat = torch.tensor(X[prep["cat_cols"]].values, dtype=torch.long)
    num = X[prep["num_cols"]].fillna(prep["med"])          # пропуски -> медиана из train
    num = (num - prep["mean"]) / prep["std"]               # масштабирование по train
    x_num = torch.tensor(num.values, dtype=torch.float32)
    return x_cat, x_num


# ---------------------------------------------------------------------------
# Обучение
# ---------------------------------------------------------------------------
def fit_model(X_tr, y_tr, seed):
    """Обучает одну модель. Из обучающей части выделяем 20% на валидацию (ранняя остановка)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    idx_fit, idx_val = train_test_split(np.arange(len(X_tr)), test_size=0.2,
                                        stratify=y_tr, random_state=seed)
    prep = make_prep(X_tr.iloc[idx_fit])
    cat_fit, num_fit = to_tensors(X_tr.iloc[idx_fit], prep)
    cat_val, num_val = to_tensors(X_tr.iloc[idx_val], prep)
    y_fit = torch.tensor(y_tr.iloc[idx_fit].values, dtype=torch.float32)
    y_val = torch.tensor(y_tr.iloc[idx_val].values, dtype=torch.float32)

    model = TabTransformer(len(prep["cat_cols"]), len(prep["num_cols"]))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss()

    best_loss, best_state, wait = float("inf"), None, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        order = torch.randperm(len(y_fit))
        for i in range(0, len(order), BATCH_SIZE):
            b = order[i:i + BATCH_SIZE]
            opt.zero_grad()
            loss = loss_fn(model(cat_fit[b], num_fit[b]), y_fit[b])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(cat_val, num_val), y_val).item()
        if val_loss < best_loss - 1e-4:
            best_loss, wait = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    model.load_state_dict(best_state)    # возвращаем лучшую по валидации версию
    model.eval()
    return model, prep


def predict_proba(model, prep, X):
    x_cat, x_num = to_tensors(X, prep)
    with torch.no_grad():
        return torch.sigmoid(model(x_cat, x_num)).numpy()


def get_metrics(y_true, proba):
    pred = (proba >= 0.5).astype(int)
    return {"roc_auc": roc_auc_score(y_true, proba),
            "f1": f1_score(y_true, pred),
            "accuracy": accuracy_score(y_true, pred),
            "balanced_accuracy": balanced_accuracy_score(y_true, pred)}


# ---------------------------------------------------------------------------
# Эксперименты
# ---------------------------------------------------------------------------
def run_experiments(feature_sets=("A", "B", "C"), n_seeds=N_SEEDS, quick=False):
    rows = []
    for fs in feature_sets:
        X, y = load_data(fs)
        splits = get_splits(y)
        if quick:
            splits = splits[:5]
        for i, (tr, te) in enumerate(splits):
            X_tr, y_tr = X.iloc[tr], y.iloc[tr]
            X_te, y_te = X.iloc[te], y.iloc[te]
            # усредняем вероятности по нескольким случайным инициализациям
            probas = []
            for seed in range(n_seeds):
                model, prep = fit_model(X_tr, y_tr, seed)
                probas.append(predict_proba(model, prep, X_te))
            m = get_metrics(y_te, np.mean(probas, axis=0))
            rows.append({"model": "transformer", "feature_set": fs,
                         "repeat": i // 5, "fold": i % 5, **m})
            print(f"набор {fs}, фолд {i + 1}/{len(splits)}: AUC = {m['roc_auc']:.3f}", flush=True)

        # сохраняем после каждого набора, чтобы не потерять результаты
        RESULTS_DIR.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(RESULTS_DIR / "results_transformer.csv", index=False)

    df = pd.DataFrame(rows)
    print("\nСреднее ± std по фолдам:")
    print(df.groupby("feature_set")[["roc_auc", "f1", "accuracy", "balanced_accuracy"]]
          .agg(["mean", "std"]).round(3).to_string())
    return df


def plot_attention(feature_set="B", n_seeds=N_SEEDS):
    """Среднее внимание [CLS] к признакам. Только иллюстрация, не строгий вывод."""
    X, y = load_data(feature_set)
    all_attn = []
    for seed in range(n_seeds):
        model, prep = fit_model(X, y, seed)
        x_cat, x_num = to_tensors(X, prep)
        with torch.no_grad():
            _, attn = model(x_cat, x_num, need_attn=True)
        all_attn.append(attn.mean(0).numpy())
    attn = np.mean(all_attn, axis=0)

    names = prep["cat_cols"] + prep["num_cols"]   # порядок токенов в модели
    order = np.argsort(attn)
    plt.figure(figsize=(8, 5))
    plt.barh([names[i] for i in order], attn[order])
    plt.xlabel("среднее внимание [CLS]")
    plt.title(f"Куда смотрит [CLS], набор {feature_set}")
    plt.tight_layout()
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"attention_{feature_set}.png"
    plt.savefig(out, dpi=150)
    print("картинка сохранена:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="быстрая проверка")
    args = parser.parse_args()
    run_experiments(n_seeds=1 if args.quick else N_SEEDS, quick=args.quick)
    plot_attention("B", n_seeds=1 if args.quick else N_SEEDS)
