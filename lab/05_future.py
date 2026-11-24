"""Шаг 5. Проверка на новых данных: обучение на прошлом, тест на будущем."""
from common import *

header(5, "Проверка на новых данных",
       "сохраняется ли качество, если обучить метод на прошлых неделях и проверить на следующих?")

df = dedupe(load())
train, test = split_time(df, last_train_week=8)
print("Протокол П5: обучение на неделях 1–8, тест на неделях 9–12, повторные записи удалены.\n")

pred = {}
for name, model in (("базовый", baseline()), ("метод", proposed())):
    pred[name] = model.fit(*xy(train)).predict(test[FEATURES].values)

print("Доля обнаруженных атак (полнота) по типам атак:\n")
print(f"{'тип атаки':12s} {'записей в обучении':>19s} {'в тесте':>8s} {'базовый':>8s} {'метод':>7s}")
print("-" * 58)
for fam in ("scan", "bruteforce", "ddos"):
    m = (test.family == fam).values
    print(f"{fam:12s} {(train.family == fam).sum():19d} {m.sum():8d} "
          f"{pred['базовый'][m].mean():8.2f} {pred['метод'][m].mean():7.2f}")
print("-" * 58)

m = (test.family == "benign").values
print(f"\nЛожные тревоги на обычном трафике (доля обычных потоков, признанных атакой):")
print(f"  базовый {pred['базовый'][m].mean():.2f}, метод {pred['метод'][m].mean():.2f}")

tr4, te4 = split_group(df, seed=0)
f4 = f1(te4.label.values, proposed().fit(*xy(tr4)).predict(te4[FEATURES].values))
f5 = f1(test.label.values, pred["метод"])
print(f"\nF1 исследуемого метода: протокол П4 (шаг 2) {f4:.3f} → протокол П5 {f5:.3f}")

footer("атаки известных типов обнаруживаются хорошо, а тип ddos, которого не было в обучении, "
       "почти не обнаруживается. Лабораторная оценка (П1–П4) этого не показывает.",
       "в наборе 27,6 % атак, а в реальном потоке их доли процента. "
       "Сколько тревог тогда окажутся настоящими? (шаг 6)")
