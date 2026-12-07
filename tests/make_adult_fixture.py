"""Write SYNTHETIC files in the exact UCI Adult format (adult.data / adult.test).

Used only to test the Adult code path offline. The values are generated, NOT real census data;
never report results computed on this fixture. Run the real experiments on the downloaded files.

    python tests/make_adult_fixture.py data_fixture/raw/adult
"""
import os
import sys

import numpy as np

EDU = ["Preschool", "1st-4th", "5th-6th", "7th-8th", "9th", "10th", "11th", "12th", "HS-grad",
       "Some-college", "Assoc-voc", "Assoc-acdm", "Bachelors", "Masters", "Prof-school", "Doctorate"]
EDU_P = np.array([1, 2, 4, 8, 6, 12, 15, 6, 160, 110, 21, 16, 80, 27, 9, 6], float)
WORK = ["Private", "Self-emp-not-inc", "Self-emp-inc", "Federal-gov", "Local-gov", "State-gov", "Without-pay"]
MAR = ["Married-civ-spouse", "Divorced", "Never-married", "Separated", "Widowed", "Married-spouse-absent"]
OCC = ["Tech-support", "Craft-repair", "Other-service", "Sales", "Exec-managerial", "Prof-specialty",
       "Handlers-cleaners", "Machine-op-inspct", "Adm-clerical", "Farming-fishing", "Transport-moving"]
REL = ["Wife", "Own-child", "Husband", "Not-in-family", "Other-relative", "Unmarried"]
RACE = ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"]
RACE_P = np.array([85, 10, 3, 1, 1], float)
COUNTRY = ["United-States", "Mexico", "Philippines", "Germany", "Canada", "India", "England"]
COUNTRY_P = np.array([90, 3, 2, 1.5, 1.5, 1, 1], float)


def _rows(n, rng):
    out = []
    for _ in range(n):
        age = int(np.clip(rng.normal(38, 13), 17, 90))
        e = int(rng.choice(16, p=EDU_P / EDU_P.sum()))
        sex = "Male" if rng.random() < 0.67 else "Female"
        hours = int(np.clip(rng.normal(41 if sex == "Male" else 36, 11), 1, 99))
        gain = int(rng.choice([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3103, 5178, 7688, 15024]))
        loss = int(rng.choice([0] * 20 + [1902, 1977]))
        score = 0.15 * (e - 8) + 0.03 * (age - 38) + 0.03 * (hours - 40) + (0.6 if sex == "Male" else 0) + gain / 5000
        inc = ">50K" if rng.random() < 1 / (1 + np.exp(-(score - 1.2))) else "<=50K"
        work = rng.choice(WORK, p=[0.74, 0.08, 0.035, 0.03, 0.065, 0.045, 0.005])
        occ = rng.choice(OCC)
        nat = rng.choice(COUNTRY, p=COUNTRY_P / COUNTRY_P.sum())
        if rng.random() < 0.05:
            work = "?"
        if rng.random() < 0.05:
            occ = "?"
        if rng.random() < 0.02:
            nat = "?"
        rel = "Husband" if (sex == "Male" and rng.random() < 0.6) else rng.choice(REL)
        out.append([age, work, int(rng.integers(20000, 600000)), EDU[e], e + 1, rng.choice(MAR), occ, rel,
                    rng.choice(RACE, p=RACE_P / RACE_P.sum()), sex, gain, loss, hours, nat, inc])
    return out


def write_fixture(folder, n=3000, seed=0):
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = _rows(n, rng)
    k = int(n * 2 / 3)
    with open(os.path.join(folder, "adult.data"), "w") as f:
        for r in rows[:k]:
            f.write(", ".join(map(str, r)) + "\n")
        f.write(", ".join(map(str, rows[0])) + "\n")  # one exact duplicate, like the real file
        f.write("\n")
    with open(os.path.join(folder, "adult.test"), "w") as f:
        f.write("|1x3 Cross validator\n")
        for r in rows[k:]:
            f.write(", ".join(map(str, r[:-1] + [r[-1] + "."])) + "\n")
    return folder


if __name__ == "__main__":
    print(write_fixture(sys.argv[1] if len(sys.argv) > 1 else "data_fixture/raw/adult"))
