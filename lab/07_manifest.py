"""Шаг 7. Воспроизводимость: фиксация условий эксперимента."""
import hashlib, json, os, platform, subprocess
import numpy, pandas, scipy, sklearn, statsmodels
from common import *

df = dedupe(load())
tr, te = split_group(df, seed=0)
score = f1(te.label.values, proposed(0).fit(*xy(tr)).predict(te[FEATURES].values))


def git(*a):
    try:
        return subprocess.check_output(["git", *a], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


commit, dirty = git("rev-parse", "--short", "HEAD"), git("status", "--porcelain")
manifest = {
    "данные_sha256": hashlib.sha256(open("data/flows.csv", "rb").read()).hexdigest()[:16],
    "протокол": "П4: повторные записи удалены, разбиение по узлам 70/30, затравка 0",
    "F1_исследуемого_метода": round(score, 4),
    "python": platform.python_version(),
    "библиотеки": {k.__name__: k.__version__ for k in (numpy, pandas, scipy, sklearn, statsmodels)},
    "git_commit": commit or "нет",
    "git_есть_незакоммиченные_изменения": bool(dirty) if commit else None,
}
os.makedirs("results", exist_ok=True)
json.dump(manifest, open("results/manifest.json", "w"), ensure_ascii=False, indent=2)

header(7, "Фиксация условий", "что нужно записать, чтобы другой человек повторил результат?")
print("Условия эксперимента (записаны в results/manifest.json):\n")
rows = [
    ("Данные, SHA-256 (16 символов)", manifest["данные_sha256"]),
    ("Протокол оценки", manifest["протокол"]),
    ("F1 исследуемого метода", f"{score:.4f}"),
    ("Python", manifest["python"]),
    ("Библиотеки", ", ".join(f"{k} {v}" for k, v in manifest["библиотеки"].items())),
    ("Коммит git", manifest["git_commit"]),
    ("Незакоммиченные изменения", {True: "есть", False: "нет", None: "git не используется"}[manifest["git_есть_незакоммиченные_изменения"]]),
]
for k, v in rows:
    print(f"  {k:32s} {v}")
if dirty:
    footer("результат не воспроизводим по коммиту: есть незакоммиченные изменения. "
           "Выполните git add -A и git commit и запустите шаг снова.")
else:
    footer("условия зафиксированы: результат воспроизводим по коммиту, данным и версиям библиотек.")
