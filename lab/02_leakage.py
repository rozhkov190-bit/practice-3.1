"""Шаг 2. Проверка утечки данных между обучающей и тестовой выборками.

Протоколы оценки различаются двумя факторами:
  – способ разбиения: случайное по записям или по узлам (узел целиком в одной выборке);
  – повторные записи: сохранены в данных или удалены до разбиения.
"""
from common import *

df = load()


def n_copies(train, test):
    """Число тестовых записей, у которых в обучающей выборке есть запись с тем же вектором признаков."""
    seen = set(map(tuple, train[FEATURES].round(6).values))
    return sum(tuple(r) in seen for r in test[FEATURES].round(6).values)


# (название, способ разбиения, повторные записи, функция формирования выборок)
protocols = [
    ("П1", "случайное по записям", "сохранены", lambda: split_random(df, 0)),
    ("П2", "случайное по записям", "удалены",   lambda: split_random(dedupe(df), 0)),
    ("П3", "по узлам",             "сохранены", lambda: split_group(df, 0)),
    ("П4", "по узлам",             "удалены",   lambda: split_group(dedupe(df), 0)),
]

header(2, "Поиск утечки", "есть ли в тесте записи или узлы, которые модель уже видела при обучении?")
print(f"Данные: {len(df)} записей, из них уникальных по признакам {len(dedupe(df))}\n")
print("П1 – протокол шага 1. П4 – протокол без обоих источников утечки.\n")

header = (f"{'':3s} {'разбиение':22s} {'повторные':10s} {'тест: записи с':>15s} {'общих':>6s} "
          f"{'F1':>7s} {'F1':>7s} {'ΔF1':>7s}")
sub = (f"{'':3s} {'':22s} {'записи':10s} {'копией в обуч.':>15s} {'узлов':>6s} "
       f"{'базовый':>7s} {'метод':>7s} {'':>7s}")
print(header)
print(sub)
print("-" * len(header))

delta = {}
for tag, split, dup, make in protocols:
    tr, te = make()
    ncopy = n_copies(tr, te)
    shared = len(set(tr.host_id) & set(te.host_id))
    f = []
    for model in (baseline(), proposed()):
        model.fit(*xy(tr))
        f.append(f1(te.label.values, model.predict(te[FEATURES].values)))
    delta[tag] = f[1] - f[0]
    print(f"{tag:3s} {split:22s} {dup:10s} {ncopy / len(te):14.1%} {shared:6d} "
          f"{f[0]:7.3f} {f[1]:7.3f} {f[1] - f[0]:+7.3f}")

print(f"\nВклад повторных записей (П1 → П2): {delta['П2'] - delta['П1']:+.3f}")
print(f"Вклад общих узлов (П1 → П3):       {delta['П3'] - delta['П1']:+.3f}")

footer(f"основной источник утечки – общие узлы. По корректному протоколу П4 ΔF1 = {delta['П4']:+.3f}, "
       f"а не {delta['П1']:+.3f}.",
       "П4 оценен на одном разбиении узлов. Устойчив ли этот результат к выбору разбиения? (шаг 3)")
