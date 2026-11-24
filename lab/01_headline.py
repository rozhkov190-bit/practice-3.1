"""Шаг 1. Исходное утверждение."""
from common import *

header(1, "Исходное утверждение",
       "насколько исследуемый метод лучше базового при обычной оценке?")

df = load()
print(f"Данные: {len(df)} записей, доля атак {df.label.mean():.1%}")
print("Протокол П1: записи случайно делятся на обучение (70 %) и тест (30 %)\n")

train, test = split_random(df, seed=0)
f_base = f1(test.label.values, baseline().fit(*xy(train)).predict(test[FEATURES].values))
f_meth = f1(test.label.values, proposed().fit(*xy(train)).predict(test[FEATURES].values))

print(f"{'метод':36s} {'F1':>6s}")
print("-" * 43)
print(f"{'базовый (логистическая регрессия)':36s} {f_base:6.3f}")
print(f"{'исследуемый (случайный лес)':36s} {f_meth:6.3f}")
print("-" * 43)
print(f"{'ΔF1 = исследуемый − базовый':36s} {f_meth - f_base:+6.3f}")

footer(f"по протоколу П1 исследуемый метод лучше базового на {f_meth - f_base:.3f} F1.",
       "не завышена ли эта оценка из-за «подсказок» в тестовых данных? (шаг 2)")
