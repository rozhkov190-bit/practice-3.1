"""Генерация учебного набора сетевых потоков (синтетика, детерминированная).

Набор намеренно содержит три «ловушки», которые разбираются в практике:
  1) дубликаты записей (поток экспортирован дважды),
  2) один и тот же узел встречается и в обучении, и в тесте,
  3) со временем появляется новое семейство атак (дрейф).
"""
import numpy as np
import pandas as pd

SEED = 31
HOSTS, WEEKS, PER_HOST_WEEK = 60, 12, 22
FEATURES = ["duration", "bytes_out", "bytes_in", "packets", "distinct_ports",
            "failed_logins", "syn_ratio", "mean_iat", "payload_entropy", "rare_dst"]

rng = np.random.default_rng(SEED)
d = len(FEATURES)

host_profile = rng.normal(0, 1.2, size=(HOSTS, d))           # «отпечаток» узла
infected = rng.random(HOSTS) < 0.25                           # часть узлов заражена
p_attack = np.where(infected, 0.65, 0.04)                     # доля атак зависит от узла

shift = {                                                     # как атака меняет признаки
    "scan":       np.array([0, 0, 0, 2.0, 3.2, 0, 2.8, 0, 0, 0]),
    "bruteforce": np.array([0, 0, 0, 0, 0, 3.4, 1.6, -2.4, 0, 0]),
    "ddos":       np.array([0, 0, 3.0, 2.0, 0, 0, 0, 0, 0, 0]),          # появляется с 9-й недели
}

rows = []
for h in range(HOSTS):
    for w in range(1, WEEKS + 1):
        for _ in range(PER_HOST_WEEK):
            attack = rng.random() < p_attack[h]
            fam = "benign"
            x = host_profile[h] + rng.normal(0, 1.0, d)
            if attack:
                fams = ["scan", "bruteforce"] if w <= 8 else ["scan", "bruteforce", "ddos", "ddos"]
                fam = fams[rng.integers(len(fams))]
                x = x + shift[fam]
            rows.append([h, w, int(attack), fam, *x])

df = pd.DataFrame(rows, columns=["host_id", "week", "label", "family", *FEATURES])

# ловушка 1: 30 % атак записаны дважды (повторный экспорт потока)
dup = df[(df.label == 1)].sample(frac=0.30, random_state=SEED)
df = pd.concat([df, dup], ignore_index=True)

df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
df.insert(0, "flow_id", range(len(df)))
df.to_csv("data/flows.csv", index=False)
print(f"data/flows.csv: {len(df)} строк, доля атак {df.label.mean():.1%}")
