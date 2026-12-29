"""Made-up inputs in the layout of the real files (no printed target of the report is used here).
    python3 test/make_fake.py <O*NET 27.0 Task Statements.txt> <out folder> [seed]
O*NET task statements are a sample of the real public file; everything else (ratings, patents, AI flags, crosswalks,
ACS persons) is made up with the real column names."""
import os, sys
import numpy as np
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 5087)
for d in ["onet", "patentsview", "aipd", "crosswalks", "acs"]:
    os.makedirs(os.path.join(out, d), exist_ok=True)

# ---- O*NET: 60 real occupations, including pairs that share task texts, and one with no rated task
ts = pd.read_csv(src, sep="\t", dtype={"Task ID": str}, keep_default_na=False, na_values=[""])
dup = ts[ts.duplicated("Task", keep=False)]
occ_dup = list(dup["O*NET-SOC Code"].drop_duplicates().sample(14, random_state=1))
unrated = ts.groupby("O*NET-SOC Code")["Task Type"].apply(lambda s: s.isna().all())
occ_unr = list(unrated[unrated].index[:2])
rest = [o for o in ts["O*NET-SOC Code"].unique() if o not in occ_dup + occ_unr]
occs = occ_dup + occ_unr + list(rng.choice(rest, 44, replace=False))
T = ts[ts["O*NET-SOC Code"].isin(occs)].copy()
T.to_csv(os.path.join(out, "onet/Task Statements.txt"), sep="\t", index=False)

rows = []
for r in T[T["Task Type"].notna()].itertuples(index=False):
    o, tid = r[0], r[1]
    im = float(np.clip(rng.normal(3.8, 0.7), 1, 5)).__round__(2)
    sup = "Y" if rng.random() < 0.04 else "N"
    rows.append((o, tid, "IM", "", im, int(rng.integers(8, 90)), round(rng.uniform(.05, .3), 4), "", "", sup, "08/2022", "Incumbent"))
    rows.append((o, tid, "RT", "", round(rng.uniform(40, 100), 2), int(rng.integers(8, 90)), "", "", "", "N", "08/2022", "Incumbent"))
    for c in range(1, 8):
        rows.append((o, tid, "FT", c, round(rng.uniform(0, 40), 2), int(rng.integers(8, 90)), "", "", "", "N", "08/2022", "Incumbent"))
R = pd.DataFrame(rows, columns=["O*NET-SOC Code", "Task ID", "Scale ID", "Category", "Data Value", "N", "Standard Error",
                                "Lower CI Bound", "Upper CI Bound", "Recommend Suppress", "Date", "Domain Source"])
R.to_csv(os.path.join(out, "onet/Task Ratings.txt"), sep="\t", index=False)

# ---- patents: titles built from task words (so some match), plus filler titles
vocab = ("method system apparatus device assembly process composition circuit control means vehicle sensor signal data "
         "network image module unit structure material layer valve engine fluid optical wireless memory display").split()
cats = ["ml", "evo", "nlp", "speech", "vision", "kr", "planning", "hardware"]
prof = {o: rng.dirichlet(np.ones(8) * 0.4) for o in occs}          # each occupation leans to some AI categories
ai_rate = {o: rng.uniform(0.0, 0.5) for o in occs}
texts = T[["O*NET-SOC Code", "Task"]].drop_duplicates("Task").values
years = np.arange(1976, 2022)
w_year = np.exp((years - 1976) / 18.0); w_year /= w_year.sum()
P = []


def title_from(task, keep):
    w = task.rstrip(".").split()
    k = max(2, int(round(len(w) * keep)))
    idx = np.sort(rng.choice(len(w), k, replace=False))
    extra = list(rng.choice(vocab, int(rng.integers(0, 3))))
    return " ".join([w[i] for i in idx] + extra)


def add(title, occ):
    yr = int(rng.choice(years, p=w_year))
    if occ is not None and rng.random() < ai_rate[occ]:
        flags = (rng.random(8) < prof[occ] * 2.2).astype(int)
    else:
        flags = (rng.random(8) < 0.01).astype(int)
    P.append((title, yr, flags))


for o, task in texts[rng.permutation(len(texts))[:700]]:
    for _ in range(int(rng.integers(1, 12))):
        add(title_from(task, rng.uniform(0.6, 1.0)), o)
for o, task in texts[rng.permutation(len(texts))[:4]]:           # popular tasks: the 200 cap binds
    for _ in range(int(rng.integers(230, 300))):
        add(title_from(task, rng.uniform(0.75, 1.0)), o)
o_hot, task_hot = texts[rng.integers(len(texts))]                    # one task with many AI patents: the AI cap binds
for _ in range(650):
    yr = int(rng.choice(years, p=w_year))
    P.append((title_from(task_hot, rng.uniform(0.75, 1.0)), yr, (rng.random(8) < np.r_[.5, .1, .2, .1, .2, .3, .6, .2]).astype(int)))
for _ in range(4000):
    add(" ".join(rng.choice(vocab, int(rng.integers(3, 9)))), None)

order = rng.permutation(len(P))
pat_rows, aipd_rows = [], []
num = 3930271
for j, i in enumerate(order):
    title, yr, flags = P[i]
    num += int(rng.integers(1, 400))
    design = rng.random() < 0.06
    pid = f"D{num % 900000}" if design else str(num)
    date = f"{yr}-{int(rng.integers(1, 13)):02d}-{int(rng.integers(1, 29)):02d}"
    wd = 1 if rng.random() < 0.003 else 0
    pat_rows.append((pid, "design" if design else "utility", date, title, "S1" if design else "B1",
                     int(rng.integers(1, 40)), wd, f"ipg{str(yr)[2:]}0101.xml"))
    if flags.any() or rng.random() < 0.02:
        sc = np.where(flags == 1, rng.uniform(0.5, 1, 8), rng.uniform(0, 0.5, 8))
        doc = ("0" + pid) if (not design and rng.random() < 0.5) else pid   # leading zero as in some AIPD ids
        aipd_rows.append([doc, 1, date] + list(np.round(sc, 4)) + list(flags) + [int(flags.any())])
for k in range(300):                                                       # applications: flag_patent = 0
    f = (rng.random(8) < 0.3).astype(int)
    aipd_rows.append([f"2015{k:07d}", 0, "2015-06-01"] + list(np.round(rng.uniform(0, 1, 8), 4)) + list(f) + [int(f.any())])
app = [(f"{int(r[2][:4]) - 3}/{k:06d}", r[0], "utility" if r[1] == "utility" else "design",
        f"{int(r[2][:4]) - int(rng.integers(0, 5))}-{r[2][5:]}", "", "FALSE") for k, r in enumerate(pat_rows)]
pd.DataFrame(app, columns=["application_id", "patent_id", "patent_application_type", "filing_date", "series_code",
                           "rule_47_flag"]).to_csv(os.path.join(out, "patentsview/g_application.tsv"), sep="\t", index=False)
pd.DataFrame(pat_rows, columns=["patent_id", "patent_type", "patent_date", "patent_title", "wipo_kind", "num_claims",
                                "withdrawn", "filename"]).to_csv(os.path.join(out, "patentsview/g_patent.tsv"), sep="\t", index=False)
pd.DataFrame(aipd_rows, columns=["doc_id", "flag_patent", "pub_dt"] + [f"ai_score_{c}" for c in cats] +
             [f"predict50_{c}" for c in cats] + ["predict50_any_ai"]).to_csv(os.path.join(out, "aipd/ai_model_predictions.csv"), index=False)

# ---- crosswalks: O*NET to occ1990dd (many to one, two O*NET codes absent), occ1990 to occ1990dd
dd = sorted(rng.choice(np.arange(4, 890), 24, replace=False))
on_map = {o: int(rng.choice(dd)) for o in occs[:-2]}
for a_, b_ in zip(occ_dup[0:6:2], occ_dup[1:6:2]):                         # some sharing pairs in one census occupation
    on_map[b_] = on_map[a_]
pd.DataFrame({"onetsoccode": list(on_map), "occ1990dd": list(on_map.values())}).to_csv(
    os.path.join(out, "crosswalks/onet_occ1990dd.csv"), index=False)
xw = []
for d in dd + [905]:
    for _ in range(int(rng.integers(1, 4))):
        xw.append((int(rng.integers(3, 900)) if rng.random() < 0.8 else d, d))
xw = pd.DataFrame(xw, columns=["occ", "occ1990dd"]).drop_duplicates("occ")
xw.to_csv(os.path.join(out, "crosswalks/occ1990_occ1990dd.csv"), index=False)

# ---- ACS 2019 persons, IPUMS names
n = 30000
size = dict(zip(xw["occ"], rng.lognormal(0, 1.2, len(xw))))
codes = list(size); pw = np.array([size[c] for c in codes]); pw /= pw.sum()
age = rng.integers(0, 95, n)
works = (age >= 16) & (age <= 75) & (rng.random(n) < 0.72)
occ = np.where(works, rng.choice(codes, n, p=pw), 999)
hrs = np.where(works, np.clip(rng.normal(39, 11, n).round(), 1, 99), 0).astype(int)
wk2 = np.where(works, rng.choice([1, 2, 3, 4, 5, 6], n, p=[.05, .06, .07, .07, .05, .70]), 0)
gq = rng.choice([1, 2, 3, 4], n, p=[.95, .01, .02, .02])
pd.DataFrame({"YEAR": 2019, "SAMPLE": 201901, "SERIAL": np.arange(1, n + 1) // 2 + 1, "PERNUM": np.arange(n) % 2 + 1,
              "PERWT": rng.integers(5, 300, n), "GQ": gq, "AGE": age, "EMPSTAT": np.where(works, 1, 3),
              "OCC1990": occ, "UHRSWORK": hrs, "WKSWORK2": wk2}).to_csv(os.path.join(out, "acs/usa_2019.csv"), index=False)
print(f"made-up inputs in {out}: tasks {len(T)}, patents {len(pat_rows)}, aipd rows {len(aipd_rows)}, persons {n}")
