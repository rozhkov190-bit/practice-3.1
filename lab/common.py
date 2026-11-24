"""Общие функции практики."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["duration", "bytes_out", "bytes_in", "packets", "distinct_ports",
            "failed_logins", "syn_ratio", "mean_iat", "payload_entropy", "rare_dst"]


def load():
    return pd.read_csv("data/flows.csv")


def baseline(seed=0):
    """Базовый метод: логистическая регрессия."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def proposed(seed=0, **kw):
    """Исследуемый метод: случайный лес."""
    params = dict(n_estimators=200, random_state=seed, n_jobs=-1)
    params.update(kw)
    return RandomForestClassifier(**params)


def xy(df):
    return df[FEATURES].values, df["label"].values


def dedupe(df):
    """Убрать повторные записи одного и того же потока (одинаковые признаки)."""
    return df.drop_duplicates(subset=FEATURES).reset_index(drop=True)


def split_random(df, seed=0, test_size=0.3):
    from sklearn.model_selection import train_test_split
    tr, te = train_test_split(df, test_size=test_size, random_state=seed)
    return tr, te


def split_group(df, seed=0, test_size=0.3):
    """Разбиение по узлам: один узел целиком в обучении или целиком в тесте."""
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    a, b = next(gss.split(df, groups=df["host_id"]))
    return df.iloc[a], df.iloc[b]


def split_time(df, last_train_week=8):
    return df[df.week <= last_train_week], df[df.week > last_train_week]


def f1(y, p):
    from sklearn.metrics import f1_score
    return f1_score(y, p)


def header(step, title, question):
    print("=" * 72)
    print(f"ШАГ {step}. {title}")
    print(f"Вопрос шага: {question}")
    print("=" * 72 + "\n")


def footer(conclusion, next_question=None):
    print("\nВЫВОД: " + conclusion)
    if next_question:
        print("ДАЛЕЕ: " + next_question)
