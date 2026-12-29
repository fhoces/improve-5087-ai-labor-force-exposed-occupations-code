"""All tests: python3 test/run_tests.py   (from the working folder). Writes out/checks.txt and test/RESULTS.txt.
Made-up inputs in test/fake (test/make_fake.py). No number here is a result of the study."""
import csv, os, shutil, sys, tempfile, importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "code"), HERE]
from settings import SETTINGS, MAIN_ROW
import chain, standin_embedder, reference, compare_table4

FAKE = os.path.join(HERE, "fake")
checks = []


def check(name, ok, detail):
    checks.append(f"{'PASS' if ok else 'FAIL'}\t{name}\t{detail}")
    return ok


def shares(mod, indir, emb, **over):
    S = dict(SETTINGS); S.update(over)
    t, _ = mod.run_chain(indir, emb, S)
    return {r.technology: (r.share, r.mean, r.sd) for r in t.itertuples()}


def gap(a, b):
    """Largest difference over the nine rows: the share, and the mean and SD of census-occupation exposure
    (relative), so that a change in the continuous step shows even when no occupation crosses the cut-off."""
    g = 0.0
    for k in b:
        x, y = a[k], b[k]
        if not all(np.isfinite(x)):
            return np.inf
        g = max(g, abs(x[0] - y[0]), abs(x[1] - y[1]) / max(abs(y[1]), 1e-12), abs(x[2] - y[2]) / max(abs(y[2]), 1e-12))
    return g


# ---- T0: side checks of the O*NET 27.0 edition on the real public task file
tg = {r["item"]: r for r in csv.DictReader(open(os.path.join(HERE, "targets.tsv")), delimiter="\t")}
ts = pd.read_csv(os.path.join(ROOT, "inputs/onet27/Task Statements.txt"), sep="\t", dtype=str)
nu = ts["Task"].str.strip().nunique()
check("T0a unique O*NET 27.0 task statements vs 'almost 18,000' (page 7)", 17000 <= nu <= 17999, f"ours {nu}, printed almost 18000")
sh = (ts["Date"].str[-4:].astype(int) <= 2018).mean()
check("T0b share of tasks last updated 2018 or earlier vs '50 percent' (page 6)", round(sh, 2) == float(tg["onet_share_updated_by_2018"]["target"]),
      f"ours {sh:.4f}, printed 0.50")

# ---- T1: hand-computed case
hd = tempfile.mkdtemp(prefix="hand5087-")
for sub in ["onet", "patentsview", "aipd", "crosswalks", "acs"]:
    os.makedirs(os.path.join(hd, sub))
TS = [("11-0001.00", "1", "alpha task"), ("11-0001.00", "2", "beta task"), ("11-0002.00", "3", "gamma task"),
      ("11-0002.00", "4", "beta task"), ("11-0003.00", "5", "delta task"), ("11-0004.00", "6", "alpha task")]
pd.DataFrame([(o, i, t, "Core", 10, "08/2022", "Incumbent") for o, i, t in TS],
             columns=["O*NET-SOC Code", "Task ID", "Task", "Task Type", "Incumbents Responding", "Date", "Domain Source"]
             ).to_csv(os.path.join(hd, "onet/Task Statements.txt"), sep="\t", index=False)
IMP = {"1": 5, "2": 2, "3": 5, "4": 1, "5": 3, "6": 1}
pd.DataFrame([(o, i, "IM", "", IMP[i], 10, "", "", "", "N", "08/2022", "Incumbent") for o, i, _ in TS],
             columns=["O*NET-SOC Code", "Task ID", "Scale ID", "Category", "Data Value", "N", "Standard Error", "Lower CI Bound",
                      "Upper CI Bound", "Recommend Suppress", "Date", "Domain Source"]).to_csv(os.path.join(hd, "onet/Task Ratings.txt"), sep="\t", index=False)
PT = [("1", "1976-03-02", "p alpha one"), ("2", "1976-05-04", "p beta"), ("3", "1977-01-01", "p gamma"),
      ("4", "1977-02-01", "p alpha two"), ("5", "2020-02-01", "p alpha late"), ("6", "1977-03-01", "p near gamma")]
pd.DataFrame([(i, "utility", d, t, "B1", 3, 0, "x") for i, d, t in PT],
             columns=["patent_id", "patent_type", "patent_date", "patent_title", "wipo_kind", "num_claims", "withdrawn", "filename"]
             ).to_csv(os.path.join(hd, "patentsview/g_patent.tsv"), sep="\t", index=False)
cats = ["ml", "evo", "nlp", "speech", "vision", "kr", "planning", "hardware"]
pd.DataFrame(columns=["doc_id", "flag_patent"] + [f"predict50_{c}" for c in cats]).to_csv(os.path.join(hd, "aipd/ai_model_predictions.csv"), index=False)
pd.DataFrame({"onetsoccode": ["11-0001.00", "11-0002.00", "11-0003.00", "11-0004.00"], "occ1990dd": ["100", "200", "300", "300"]}
             ).to_csv(os.path.join(hd, "crosswalks/onet_occ1990dd.csv"), index=False)
pd.DataFrame({"occ": ["10", "20", "30", "905"], "occ1990dd": ["100", "200", "300", "905"]}).to_csv(os.path.join(hd, "crosswalks/occ1990_occ1990dd.csv"), index=False)
pd.DataFrame([(30, 10, 40, 6, 10), (17, 10, 40, 6, 10), (65, 20, 20, 3, 20), (66, 10, 40, 6, 30), (40, 5, 50, 6, 30),
              (50, 10, 40, 6, 905), (18, 10, 0, 0, 999)], columns=["AGE", "PERWT", "UHRSWORK", "WKSWORK2", "OCC1990"]
             ).assign(GQ=1).to_csv(os.path.join(hd, "acs/usa_2019.csv"), index=False)
E = np.eye(6)
VEC = {"alpha task": E[0], "beta task": E[1], "gamma task": E[2], "delta task": E[3], "p alpha one": E[0], "p beta": E[1],
       "p gamma": E[2], "p alpha two": E[0], "p alpha late": E[0], "p near gamma": 0.79 * E[2] + np.sqrt(1 - 0.79 ** 2) * E[4]}
hand_emb = lambda texts: np.array([VEC[t] for t in texts])
S = dict(SETTINGS)
tab, _ = chain.run_chain(hd, hand_emb, S)
r = tab.set_index("technology").loc["All patents"]
# by hand: 1976 alpha 1, beta 1 -> 50, 50; 1977 gamma 1, alpha 1 -> 50, 50; 2020 out of window; 0.79 below threshold.
# C_alpha 100, C_beta 50, C_gamma 50. O*NET: A 5*100+2*50 = 600, B 5*50+1*50 = 300, C 0, D 1*100 = 100.
# census: 100 -> 600, 200 -> 300, 300 -> mean(0, 100) = 50. mean 950/3, sd (n-1).
e = np.array([600.0, 300.0, 50.0]); mu = e.mean(); sd = np.sqrt(((e - mu) ** 2).sum() / 2)
fte = np.array([10 * 40 * 51, 20 * 20 * 33, 5 * 50 * 51]); want = fte[(e - mu) / sd >= 1].sum() / fte.sum()
check("T1 hand case: share", abs(r["share"] - want) < 1e-12, f"ours {r['share']:.12f}, by hand {want:.12f} (= 20400/46350)")
check("T1 hand case: mean and sd", abs(r["mean"] - mu) < 1e-9 and abs(r["sd"] - sd) < 1e-9, f"ours {r['mean']:.6f}/{r['sd']:.6f}, by hand {mu:.6f}/{sd:.6f}")
shutil.rmtree(hd)

# ---- T2: chain against the independent reference on the made-up inputs
emb = standin_embedder.embed
ref = reference.reference(FAKE, emb)


ours = shares(chain, FAKE, emb)
d = gap(ours, ref)
check("T2 chain = independent reference, all nine rows: share, mean and SD (made-up inputs)", d < 1e-9, f"largest gap {d:.2e}")
check("T2 main row present and in (0, 1)", 0 < ours[MAIN_ROW][0] < 1, f"made-up value {ours[MAIN_ROW][0]:.6f} (no meaning)")

# ---- T3: every alternative of a switch runs and changes something
ALT = {"cap_stage": ["before", "after_category"], "patent_year": ["application"], "patent_types": ["utility"],
       "task_unit": ["task_id"], "keep_suppressed": [False], "cutoff_level": ["onet"], "cutoff_weighted": [True],
       "sd_ddof": [0], "highly_rule": ["1<=z<2"], "drop_institutional_gq": [True], "denominator": ["all"], "threshold": [0.75]}
for k, vals in ALT.items():
    for v in vals:
        got = shares(chain, FAKE, emb, **{k: v})
        g = gap(got, ours)
        check(f"T3 switch {k}={v} runs and moves the table", g > 1e-9, f"largest change {g:.4f} (made-up data)")

# ---- T4: clear stops
for name, fn in [("missing input file", lambda: chain.run_chain(os.path.join(HERE, "no-such-folder"), emb, dict(SETTINGS))),
                 ("WKSWORK1 asked on a 2019 file", lambda: shares(chain, FAKE, emb, weeks_source="WKSWORK1"))]:
    try:
        fn(); check(f"T4 stop on {name}", False, "no stop")
    except SystemExit as ex:
        check(f"T4 stop on {name}", str(ex).startswith("STOP"), str(ex)[:90])
# a renamed column in the AIPD or a crosswalk (names written from documentation, not from the files) must stop clearly
for label, rel, old, newname in [("AIPD category column", "aipd/ai_model_predictions.csv", "predict50_planning", "pred_planning"),
                                 ("AIPD id column", "aipd/ai_model_predictions.csv", "doc_id", "docid"),
                                 ("O*NET crosswalk column", "crosswalks/onet_occ1990dd.csv", "onetsoccode", "onet_soc"),
                                 ("occ1990 crosswalk column", "crosswalks/occ1990_occ1990dd.csv", "occ1990dd", "occdd")]:
    cd = tempfile.mkdtemp(prefix="cols5087-"); shutil.copytree(FAKE, cd, dirs_exist_ok=True)
    fp = os.path.join(cd, rel); lines = open(fp).read().split("\n", 1)
    open(fp, "w").write(lines[0].replace(old, newname, 1) + "\n" + lines[1])
    try:
        chain.run_chain(cd, emb, dict(SETTINGS)); check(f"T4 stop on a missing {label}", False, "no stop")
    except SystemExit as ex:
        check(f"T4 stop on a missing {label}", str(ex).startswith("STOP") and old in str(ex), str(ex)[:110])
    except Exception as ex:
        check(f"T4 stop on a missing {label}", False, f"unclear error {type(ex).__name__}: {ex}"[:110])
    shutil.rmtree(cd)
sys.argv = ["run_all.py", FAKE]
try:
    spec = importlib.util.spec_from_file_location("ra", os.path.join(ROOT, "code/run_all.py")); ra = importlib.util.module_from_spec(spec); spec.loader.exec_module(ra)
    ra.main([FAKE, "--out", tempfile.mkdtemp()]); check("T4 stop without an embedder", False, "no stop")
except SystemExit as ex:
    check("T4 stop without an embedder", str(ex).startswith("STOP"), str(ex)[:90])

# ---- T5: the match rule used for a real run
cases = [(0.150, True), (0.1449, False), (0.155, False), (0.1451, True), (0.156, False)]
check("T5 match rule on 0.15", all(compare_table4.match(v, 0.15) == w for v, w in cases), str(cases))

# ---- P1..P10: planted errors, each a change of the chain's own source in a temporary copy; T2 must fail for each
SRC = open(os.path.join(ROOT, "code/chain.py")).read()
PLANT = {
    "P1 wrong filter: ages 16 to 64": ('(a["AGE"] >= S["age_min"]) & (a["AGE"] <= S["age_max"])', '(a["AGE"] >= 16) & (a["AGE"] <= 64)'),
    "P2 wrong weight: person weight only": ('a["PERWT"] * a["UHRSWORK"].fillna(0) * weeks', 'a["PERWT"] * (a["UHRSWORK"].fillna(0) * weeks > 0)'),
    "P3 wrong merge key: OCC1990 used as occ1990dd": ('a.assign(occ=a[S["acs_occ"]].astype(str)).merge(x.drop_duplicates("occ"), on="occ", how="left")',
                                                      'a.assign(occ=a[S["acs_occ"]].astype(str), occ1990dd=a[S["acs_occ"]].astype(str))'),
    "P4 wrong aggregation: sum over O*NET occupations": ("return g.mean(), len(occ_exp)", "return g.sum(), len(occ_exp)"),
    "P5 no per-year scaling": ('100.0 * cnt["n"] / cnt.groupby("year")["n"].transform("sum")', '100.0 * cnt["n"]'),
    "P6 200 cap ignored": ('S["threshold"], S["max_matches"])', 'S["threshold"], 10 ** 9)'),
    "P7 threshold 0.75": ('S["threshold"], S["max_matches"])', '0.75, S["max_matches"])'),
    "P8 wrong category: any AI patent": ('m = m_ai[pat[short].values[m_ai["row"].values]]', 'm = m_ai'),
    "P9 cumulative to 2020": ('(matches["year"] <= S["year_end"])', '(matches["year"] <= S["year_end"] + 1)'),
    "P10 importance ignored": ('t["imp"] = t["imp"].fillna(0.0)', 't["imp"] = 1.0'),
    # P11 to P13 added at the second check (29 December 2026)
    "P11 wrong merge key: AIPD doc_id not normalised": ('out = pd.DataFrame({"pid": norm_pid(a[COLS["aipd_id"]])})',
                                                        'out = pd.DataFrame({"pid": a[COLS["aipd_id"]].astype(str)})'),
    "P12 wrong filter: relevance scale RT read as importance": ('r = r[r["Scale ID"] == S["importance_scale"]]', 'r = r[r["Scale ID"] == "RT"]'),
    "P13 wrong aggregation: one pooled total in place of each year's": ('cnt.groupby("year")["n"].transform("sum")', 'cnt["n"].sum()'),
}
caught = 0
for name, (a, b) in PLANT.items():
    assert SRC.count(a) == 1, f"plant site not found once: {name}"
    td = tempfile.mkdtemp(prefix="plant5087-")
    open(os.path.join(td, "chain_planted.py"), "w").write(SRC.replace(a, b))
    spec = importlib.util.spec_from_file_location("chain_planted", os.path.join(td, "chain_planted.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    try:
        got = shares(mod, FAKE, emb); g = gap(got, ref)
    except Exception as ex:
        g = np.inf
    shutil.rmtree(td)
    ok = g > 1e-6
    caught += ok
    main_moved = abs(got[MAIN_ROW][0] - ref[MAIN_ROW][0]) > 1e-9 if g != np.inf else True
    check(f"{name}: T2 fails as it must", ok, f"gap to reference {g:.4f}; main share {'moved' if main_moved else 'unchanged, caught by mean or SD'}")

lines = checks + [f"SUMMARY\t{sum(c.startswith('PASS') for c in checks)} of {len(checks)} checks pass; planted errors caught {caught} of {len(PLANT)}"]
os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
open(os.path.join(ROOT, "out/checks.txt"), "w").write("\n".join(lines) + "\n")
open(os.path.join(HERE, "RESULTS.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
sys.exit(0 if all(c.startswith("PASS") for c in checks) else 1)
