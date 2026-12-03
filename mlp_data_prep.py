# data_prep.py — общие функции для всей команды
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

FILE = "CMD_database_RU_full.xlsx"   # положи файл рядом со скриптом

def _load_raw():
    df = pd.read_excel(FILE, sheet_name="Database")
    # чистим названия: лишние пробелы и переносы строк
    df.columns = df.columns.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    # оставляем только Россию (547 строк: 255 здоровых, 292 больных)
    return df[df["Ethnicity"] == 0].reset_index(drop=True)

def load_data(feature_set="A"):
    """Возвращает X (DataFrame) и y (Series). feature_set: 'A', 'B' или 'C'."""
    df = _load_raw()
    y = df["Condition"].astype(int)

    # 10 SNP идут сразу после ID; UCP1 rs3811791 убираем -> остаётся 9
    snp_cols = [c for c in df.columns[1:11] if "rs3811791" not in c]
    assert len(snp_cols) == 9
    X = df[snp_cols].astype(float) - 1      # 1/2/3 -> 0/1/2 (число минорных аллелей)
    X["Age"] = df["Age"]
    X["Sex"] = df["Sex"] - 1                # 1/2 -> 0/1

    if feature_set in ("B", "C"):
        X["BMI"] = df["BMI"]
    if feature_set == "C":
        # в названии "Height, сm" буква "с" кириллическая, поэтому ищем по началу названия
        for prefix in ["BF%", "Musle mass", "Visceral fat", "Waist circumference",
                       "Height", "Weight, kg"]:
            col = [c for c in df.columns if c.startswith(prefix)][0]
            if df[col].isna().mean() < 0.05:    # берём только если пропусков < 5%
                X[col] = df[col]
            else:
                print("Пропущен признак (много пропусков):", col)
    return X, y

def get_splits(y):
    """25 пар (train_idx, test_idx): 5 фолдов x 5 повторов, random_state=42."""
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    return list(rskf.split(y, y))
