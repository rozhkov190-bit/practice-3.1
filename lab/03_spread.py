"""Шаг 3. Устойчивость результата: повторные разбиения и доверительный интервал."""
import numpy as np
from scipy import stats
from common import *

N_REPEATS = 10        # ЗАДАНИЕ: выполните для 3 и для 30

header(3, "Устойчивость результата",
       "как меняется ΔF1 при другом разбиении узлов и есть ли преимущество в среднем?")

df = dedupe(load())
print(f"Протокол П4 повторяется {N_REPEATS} раз, каждый раз узлы делятся на обучение и тест по-новому.")
print("Разбиение 0 совпадает с разбиением шага 2.\n")

print(f"{'разбиение':>9s} {'F1 базовый':>11s} {'F1 метод':>9s} {'ΔF1':>7s}")
print("-" * 40)
d = []
for seed in range(N_REPEATS):
    tr, te = split_group(df, seed=seed)
    y, X = te.label.values, te[FEATURES].values
    fb = f1(y, baseline().fit(*xy(tr)).predict(X))
    fm = f1(y, proposed(seed).fit(*xy(tr)).predict(X))
    d.append(fm - fb)
    print(f"{seed:9d} {fb:11.3f} {fm:9.3f} {fm - fb:+7.3f}")
print("-" * 40)

d = np.array(d)
half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
lo, hi = d.mean() - half, d.mean() + half
print(f"ΔF1: среднее {d.mean():+.3f}, от {d.min():+.3f} до {d.max():+.3f}, положительна в {(d > 0).sum()} из {len(d)}")
print(f"95 % доверительный интервал для среднего ΔF1: [{lo:+.3f}; {hi:+.3f}]")
print("(приближенный: разбиения строятся из одних и тех же данных и не вполне независимы)")

verdict = ("интервал не включает 0: преимущество в среднем есть, но оно около "
           f"{d.mean():.2f}, а не 0.12" if lo > 0 else
           "интервал включает 0: преимущество не подтверждено")
footer(f"одно разбиение не дает надежной оценки, ΔF1 меняется от разбиения к разбиению; {verdict}.",
       "а если бы исследователь перебрал много вариантов метода и выбрал «лучший»? (шаг 4)")
