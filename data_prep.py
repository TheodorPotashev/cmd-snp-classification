"""Общая подготовка данных для всех трёх моделей проекта.

Использование у остальных:
    from data_prep import load_data, get_splits
    X, y = load_data('A')          # 'A', 'B' или 'C'
    splits = get_splits(y)         # 25 пар (train_idx, test_idx)
"""
import os
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

# Путь к файлу: рядом со скриптом, либо в папке загрузок
_HERE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATES = [
    os.path.join(_HERE, "CMD_database_RU_full.xlsx"),
    os.path.join(_HERE, "..", "data", "CMD_database_RU_full.xlsx"),  # структура src/ + data/
    "CMD_database_RU_full.xlsx",
    "/mnt/user-data/uploads/CMD_database_RU_full.xlsx",
]
DATA_PATH = next((p for p in _CANDIDATES if os.path.exists(p)), _CANDIDATES[0])

# --- Названия признаков (после очистки названий столбцов) ---
# 9 SNP: 10 SNP минус UCP1 rs3811791 (6 гетерозигот, нет минорных гомозигот)
DROP_SNP = "UCP1 rs3811791 (-1766AG)"

# Признаки набора C (кроме набора B). Ищем по началу названия, чтобы не зависеть
# от лишних символов (например, в "Height, сm" буква "с" кириллическая).
C_EXTRA_PREFIXES = [
    "BF%", "Musle mass, %", "Visceral fat, kg",
    "Waist circumference, cm", "Height", "Weight, kg",
]

# Запрещённые столбцы (диагнозы, давление, анализы и т.д.) для финальной проверки
FORBIDDEN_PREFIXES = [
    "ID", "Ethnicity", "Condition",
    "Dyslipidemia", "Metabolic Syndrome", "Vascular diseases", "Diabetes",
    "Heart attack", "Thyroid disease", "Increased triglycerides",
    "High blood pressure", "Increased fasting glucose", "Impared fasting glucose",
    "Systolic BP", "Diastolic BP", "Triglycerides", "Total cholesterol",
    "α - lipoproteins", "β - lipoproteins", "VLDL", "Total pritein", "Albumin",
    "Fibrinogen", "Uric acid", "Creatinine", "Total bilirubin", "Bilirubin",
    "Glucose", "Physical rating", "Desired Weight", "Max life weight",
    "Weight one year ago", "20 years", "Birth weight", "Smoking", "Currently smoking",
    "Alcohol", "History of",
]


def _find(df, prefix):
    """Найти столбец по началу названия (ровно один)."""
    cols = [c for c in df.columns if c.startswith(prefix)]
    assert len(cols) >= 1, f"не найден столбец '{prefix}'"
    return cols[0]


def _read_clean():
    """Читаем Excel, чистим названия, оставляем только Россию (Ethnicity == 0)."""
    df = pd.read_excel(DATA_PATH, sheet_name="Database")
    # убираем лишние пробелы и переносы строк в названиях
    df.columns = df.columns.str.strip().str.replace(r"\s+", " ", regex=True)
    df = df[df["Ethnicity"] == 0].reset_index(drop=True)  # 547 строк
    return df


def load_data(feature_set):
    """Вернуть X (DataFrame) и y (Series) для набора признаков 'A', 'B' или 'C'.

    A: 9 SNP + Age + Sex
    B: A + BMI
    C: B + BF%, Musle mass %, Visceral fat kg, Waist circumference, Height, Weight
    Пропуски НЕ заполняются здесь (медиану считаем внутри фолда, в Pipeline).
    """
    if feature_set not in ("A", "B", "C"):
        raise ValueError("feature_set должен быть 'A', 'B' или 'C'")

    df = _read_clean()
    y = df["Condition"].astype(int)
    y.name = "Condition"

    # SNP: первые 10 столбцов после ID, кроме UCP1 rs3811791
    snp_cols = [c for c in df.columns[1:11] if c != DROP_SNP]
    X = df[snp_cols] - 1                       # 1/2/3 -> 0/1/2 (число минорных аллелей)

    X = X.copy()
    X["Age"] = df["Age"]
    X["Sex"] = df["Sex"] - 1                   # 1 = мужчина -> 0, 2 = женщина -> 1

    if feature_set in ("B", "C"):
        X["BMI"] = df["BMI"]

    if feature_set == "C":
        for prefix in C_EXTRA_PREFIXES:
            col = _find(df, prefix)
            X[col] = df[col]
        # по условию берём только признаки, где пропусков < 5%
        too_many = [c for c in X.columns if X[c].isna().mean() >= 0.05]
        assert not too_many, f"слишком много пропусков: {too_many}"

    return X, y


def get_splits(y):
    """25 пар (train_idx, test_idx): RepeatedStratifiedKFold(5 фолдов, 5 повторов, seed 42).

    Порядок: сначала все 5 фолдов повтора 0, потом повтора 1 и т.д.
    Значит для i-го сплита: repeat = i // 5, fold = i % 5.
    """
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    return list(rskf.split(y.values.reshape(-1, 1), y.values))


if __name__ == "__main__":
    # ---------- Проверки ----------
    for fs in ["A", "B", "C"]:
        X, y = load_data(fs)
        print(f"\nНабор {fs}: X = {X.shape}")
        print("  признаки:", list(X.columns))
        print("  баланс классов (0 = здоров, 1 = болен):", y.value_counts().sort_index().to_dict())
        print("  всего пропусков:", int(X.isna().sum().sum()),
              {c: int(n) for c, n in X.isna().sum().items() if n > 0})
        # проверка на запрещённые столбцы
        bad = [c for c in X.columns for p in FORBIDDEN_PREFIXES if c.startswith(p)]
        assert not bad, f"В X есть запрещённые столбцы: {bad}"
        assert len(X) == 547 and y.value_counts().to_dict() == {1: 292, 0: 255}
        print("  запрещённых столбцов нет, 547 строк (255/292): OK")

    splits = get_splits(y)
    print("\nСплитов:", len(splits), "| размер train/test первого:", len(splits[0][0]), len(splits[0][1]))
    print("Доля больных в тесте первого сплита:", round(y.iloc[splits[0][1]].mean(), 3),
          "(в целом", round(y.mean(), 3), ")")
