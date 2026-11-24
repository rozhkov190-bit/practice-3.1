"""Шаг 4. Множественные сравнения: ложные находки при переборе вариантов."""
import numpy as np
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from common import *

ALPHA = 0.05
N_VARIANTS = 20
METHOD = "holm"       # ЗАДАНИЕ: замените на "bonferroni" и сравните

header(4, "Множественные сравнения",
       "сколько «значимых» улучшений найдется случайно, если перебрать много вариантов?")

df = dedupe(load())
tr, te = split_group(df, seed=0)
y, Xte = te.label.values, te[FEATURES].values
Xtr, ytr = xy(tr)
p_base = baseline().fit(Xtr, ytr).predict(Xte)

print(f"Имитация перебора: {N_VARIANTS} вариантов модели. Каждый вариант – базовый метод, к признакам")
print("которого добавлено 10 случайных столбцов. Полезной информации в них нет, поэтому любое")
print("найденное отличие от базового метода – ложная находка.")
print("Каждый вариант сравнивается с базовым методом критерием Мак-Немара")
print(f"(H0: доли ошибок одинаковы), уровень значимости α = {ALPHA}.\n")

pvals = []
for k in range(N_VARIANTS):
    r = np.random.default_rng(100 + k)
    A = np.hstack([Xtr, r.normal(size=(len(Xtr), 10))])
    B = np.hstack([Xte, r.normal(size=(len(Xte), 10))])
    p = baseline().fit(A, ytr).predict(B)
    n10 = int(((p == y) & (p_base != y)).sum())
    n01 = int(((p != y) & (p_base == y)).sum())
    pvals.append(mcnemar([[0, n10], [n01, 0]], exact=False, correction=True).pvalue)

reject, p_adj, _, _ = multipletests(pvals, alpha=ALPHA, method=METHOD)

print(f"{'вариант':>7s} {'p':>7s} {'p с поправкой':>14s}  {'«отличие» без поправки':>22s}  {'с поправкой':>11s}")
print("-" * 68)
for k, (pv, pa, rej) in enumerate(zip(pvals, p_adj, reject), 1):
    print(f"{k:7d} {pv:7.3f} {pa:14.3f}  {'да' if pv < ALPHA else '–':>22s}  {'да' if rej else '–':>11s}")
print("-" * 68)
raw = sum(p < ALPHA for p in pvals)
print(f"Ожидаемое число случайных «отличий» без поправки: {N_VARIANTS} × {ALPHA} = {N_VARIANTS * ALPHA:.0f}")
print(f"Найдено без поправки: {raw}, с поправкой ({METHOD}): {int(reject.sum())}")

footer(f"при переборе {N_VARIANTS} бесполезных вариантов {raw} выглядят «значимыми»; "
       "поправка на число сравнений отсекает большую часть ложных находок.",
       "все оценки до сих пор получены на тех же неделях, что и обучение. "
       "Как метод работает на новых данных? (шаг 5)")
