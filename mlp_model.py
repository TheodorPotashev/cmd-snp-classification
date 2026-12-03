# mlp_model.py — маленькая полносвязная сеть (PyTorch) для табличных данных
import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)


def make_mlp(n_in, hidden, dropout):
    """Линейный слой -> ReLU -> Dropout, повторяем для каждого скрытого слоя."""
    layers, prev = [], n_in
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, 1))  # один выход (логит болезни)
    return nn.Sequential(*layers)


def fit_predict(X_tr, y_tr, X_te, hidden=(32, 16), dropout=0.3, wd=1e-2,
                seed=0, lr=1e-3, max_epochs=300, patience=20, batch_size=64):
    """Обучает сеть на X_tr, возвращает вероятности для X_te и для X_tr.
    Всё (импутация, масштаб, ранняя остановка) считается только по X_tr."""
    X_tr = np.asarray(X_tr, dtype=float)
    X_te = np.asarray(X_te, dtype=float)
    y_tr = np.asarray(y_tr, dtype=float)

    # 80% обучение / 20% валидация для ранней остановки (внутри обучающей части фолда)
    i_in, i_val = train_test_split(np.arange(len(y_tr)), test_size=0.2,
                                   stratify=y_tr, random_state=seed)

    # медиана и масштаб — только по внутренней обучающей части
    imp = SimpleImputer(strategy="median").fit(X_tr[i_in])
    sc = StandardScaler().fit(imp.transform(X_tr[i_in]))
    prep = lambda A: torch.tensor(sc.transform(imp.transform(A)), dtype=torch.float32)

    Xi, Xv = prep(X_tr[i_in]), prep(X_tr[i_val])
    yi = torch.tensor(y_tr[i_in], dtype=torch.float32)
    yv = torch.tensor(y_tr[i_val], dtype=torch.float32)

    torch.manual_seed(seed)  # разная инициализация для разных seed
    model = make_mlp(Xi.shape[1], hidden, dropout)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)  # weight decay = L2
    gen = torch.Generator().manual_seed(seed)

    best_loss, best_state, wait = float("inf"), None, 0
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(len(yi), generator=gen)
        for k in range(0, len(yi), batch_size):
            b = perm[k:k + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xi[b]).squeeze(1), yi[b])
            loss.backward()
            opt.step()
        # ранняя остановка по loss на валидации
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xv).squeeze(1), yv).item()
        if val_loss < best_loss - 1e-4:
            best_loss, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)  # возвращаем лучшую эпоху

    model.eval()
    with torch.no_grad():
        p_te = torch.sigmoid(model(prep(X_te)).squeeze(1)).numpy()
        p_tr = torch.sigmoid(model(prep(X_tr)).squeeze(1)).numpy()
    return p_te, p_tr
