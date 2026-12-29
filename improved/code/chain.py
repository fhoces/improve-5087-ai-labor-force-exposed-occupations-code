"""The chain of Sytsma and Sousa (RAND RR-A2655-1, 2023), from patent titles and O*NET tasks to the share of
full-time-equivalent workers in occupations highly exposed to each technology (Table 4). Step names S1..S9 and
choices C1..C22 are those of the note frozen before any run (listed in out/choices.tsv). The language model is never called here: `embedder` is a function
passed in that maps a list of texts to an array of vectors."""
import os
import numpy as np
import pandas as pd

from settings import CATEGORIES, FILES, COLS, WKSWORK2_MID


class MissingInput(SystemExit):
    pass


def path(indir, key):
    p = os.path.join(indir, FILES[key])
    if not os.path.exists(p):
        raise MissingInput(f"STOP: input missing: {FILES[key]} (expected under {os.path.basename(os.path.abspath(indir))}/)")
    return p


def require_cols(df, cols, key, hint):
    """Stop with a clear message when a file lacks a column the chain reads."""
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise MissingInput(f"STOP: {FILES[key]} lacks column(s) {miss} ({hint})")


def norm_pid(s):
    """PatentsView and AIPD write patent numbers differently (leading zeros, letters for design patents)."""
    s = s.astype(str).str.strip().str.upper()
    return s.str.replace(r"^([A-Z]*)0*(\d+)$", r"\1\2", regex=True)


# ---------- S1: tasks, importance, patents, AI categories ----------

def load_tasks(indir, S):
    t = pd.read_csv(path(indir, "tasks"), sep="\t", dtype={"Task ID": str}, keep_default_na=False, na_values=[""])
    require_cols(t, ["O*NET-SOC Code", "Task ID", "Task"], "tasks", "O*NET text-file names, fixed in code/chain.py")
    t = t.rename(columns={"O*NET-SOC Code": "onet", "Task ID": "task_id", "Task": "text"})[["onet", "task_id", "text"]]
    t["text"] = t["text"].astype(str).str.strip()
    t["unit"] = t["text"] if S["task_unit"] == "text" else t["task_id"]                     # C9
    return t


def load_importance(indir, S):
    r = pd.read_csv(path(indir, "ratings"), sep="\t", dtype={"Task ID": str}, keep_default_na=False, na_values=[""])
    require_cols(r, ["O*NET-SOC Code", "Task ID", "Scale ID", "Data Value"], "ratings", "O*NET text-file names, fixed in code/chain.py")
    r = r[r["Scale ID"] == S["importance_scale"]]                                            # C10
    if not S["keep_suppressed"] and "Recommend Suppress" in r:
        r = r[r["Recommend Suppress"] != "Y"]
    r = r.rename(columns={"O*NET-SOC Code": "onet", "Task ID": "task_id", "Data Value": "imp"})
    return r[["onet", "task_id", "imp"]].drop_duplicates(["onet", "task_id"])


def load_patents(indir, S):
    p = pd.read_csv(path(indir, "patents"), sep="\t", dtype=str, keep_default_na=False, na_values=[""])
    require_cols(p, ["patent_id", "patent_type", "patent_date", "patent_title"], "patents", "PatentsView g_patent names, fixed in code/chain.py")
    if S["drop_withdrawn"] and "withdrawn" in p:
        p = p[p["withdrawn"].fillna("0").astype(str) != "1"]                                   # C8
    if S["patent_types"] == "utility":
        p = p[p["patent_type"] == "utility"]
    p = p[p["patent_title"].notna()].copy()
    p["pid"] = norm_pid(p["patent_id"])
    if S["patent_year"] == "grant":                                                         # C7
        p["year"] = pd.to_datetime(p["patent_date"]).dt.year
    else:
        a = pd.read_csv(path(indir, "applications"), sep="\t", dtype=str)
        require_cols(a, ["patent_id", "filing_date"], "applications", "PatentsView g_application names, fixed in code/chain.py")
        a["pid"] = norm_pid(a["patent_id"])
        p = p.merge(a[["pid", "filing_date"]], on="pid", how="left", validate="1:1")
        p["year"] = pd.to_datetime(p["filing_date"], errors="coerce").dt.year
    return p[["pid", "year", "patent_title"]].reset_index(drop=True)


def load_aipd(indir, S):
    a = pd.read_csv(path(indir, "aipd"), dtype={COLS["aipd_id"]: str})
    require_cols(a, [COLS["aipd_id"], COLS["aipd_is_patent"]] + [S["aipd_flag_prefix"] + short for _, short in CATEGORIES[1:]],
         "aipd", "names set in code/settings.py: COLS aipd_id, aipd_is_patent; SETTINGS aipd_flag_prefix")
    a = a[a[COLS["aipd_is_patent"]] == 1]                                                    # C6
    out = pd.DataFrame({"pid": norm_pid(a[COLS["aipd_id"]])})
    for _, short in CATEGORIES[1:]:
        out[short] = a[S["aipd_flag_prefix"] + short].fillna(0).astype(int).values == 1
    return out.drop_duplicates("pid")


# ---------- S2, S3, S4: embeddings, cosine, threshold, cap ----------

def unit_vectors(x):
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def match(task_vecs, pat_vecs, pat_index, threshold, k, chunk=100_000):
    """Pairs (task row, patent row) with cosine >= threshold, the k highest per task, ties by patent order.
    pat_index: rows of pat_vecs to search (a patent subset). Chunked so that 8 million titles need not fit at once."""
    keep = []
    for s in range(0, len(pat_index), chunk):
        idx = pat_index[s:s + chunk]
        sim = task_vecs @ pat_vecs[idx].T
        ti, pj = np.nonzero(sim >= threshold)                                                 # C3
        if len(ti):
            keep.append(pd.DataFrame({"t": ti, "p": idx[pj], "cos": sim[ti, pj]}))
            cur = pd.concat(keep).sort_values(["t", "cos", "p"], ascending=[True, False, True], kind="mergesort")
            keep = [cur.groupby("t", sort=False).head(k)]                                     # C4
    if not keep:
        return pd.DataFrame({"t": [], "p": [], "cos": []})
    return keep[0].reset_index(drop=True)


def all_matches(units, patents, aipd, embedder, S):
    """Returns {category short name or None: DataFrame(unit, pid, year)} after the cap stage of C5."""
    tv = unit_vectors(embedder(list(units)))                                                  # S2
    pv = unit_vectors(embedder(patents["patent_title"].tolist()))
    pat = patents.merge(aipd, on="pid", how="left")
    shorts = [s for _, s in CATEGORIES[1:]]
    pat[shorts] = pat[shorts].eq(True)
    pat["any_ai"] = pat[shorts].any(axis=1)

    def run(mask):
        m = match(tv, pv, np.flatnonzero(mask), S["threshold"], S["max_matches"])
        return pd.DataFrame({"unit": np.asarray(units)[m["t"].astype(int)] if len(m) else [],
                             "row": m["p"].astype(int).values})

    out = {}
    m_all = run(np.ones(len(pat), bool))
    out[None] = m_all
    if S["cap_stage"] == "after_any_ai":
        m_ai = run(pat["any_ai"].values)
    for short in shorts:
        if S["cap_stage"] == "before":
            m = m_all[pat[short].values[m_all["row"].values]]
        elif S["cap_stage"] == "after_any_ai":
            m = m_ai[pat[short].values[m_ai["row"].values]]
        elif S["cap_stage"] == "after_category":
            m = run(pat[short].values)
        else:
            raise SystemExit(f"STOP: unknown cap_stage {S['cap_stage']}")
        out[short] = m
    for key, m in out.items():
        out[key] = pd.DataFrame({"unit": m["unit"].values, "year": pat["year"].values[m["row"].values]})
    return out


# ---------- S5, S6: exposure by occupation and year, cumulative ----------

def cumulative_exposure(matches, tasks, imp, S):
    """Cumulative exposure by O*NET occupation to year_end: sum over t of sum over tasks of
    100 * patents_it / sum_i patents_it * importance_io (page 11), summed over t (page 12)."""
    m = matches[(matches["year"] >= S["year_start"]) & (matches["year"] <= S["year_end"])]
    cnt = m.groupby(["unit", "year"]).size().rename("n").reset_index()
    cnt["share"] = 100.0 * cnt["n"] / cnt.groupby("year")["n"].transform("sum")                # C11: empty years add 0
    c_unit = cnt.groupby("unit")["share"].sum()
    t = tasks.merge(imp, on=["onet", "task_id"], how="left")
    rated = t.groupby("onet")["imp"].apply(lambda s: s.notna().any())
    t["imp"] = t["imp"].fillna(0.0)                                                           # C10
    t["c"] = t["unit"].map(c_unit).fillna(0.0) * t["imp"]
    occ = t.groupby("onet")["c"].sum()
    return occ[rated.reindex(occ.index).values]                                               # occupations with no rating dropped


# ---------- S7: to census occupations ----------

def to_census(occ_exp, indir, S):
    x = pd.read_csv(path(indir, "onet_xwalk"), dtype=str)
    require_cols(x, [COLS["onet_xwalk_onet"], COLS["onet_xwalk_occ"]], "onet_xwalk", "names set in code/settings.py: COLS onet_xwalk_onet, onet_xwalk_occ")
    x = x.rename(columns={COLS["onet_xwalk_onet"]: "onet", COLS["onet_xwalk_occ"]: "occ1990dd"})[["onet", "occ1990dd"]]
    x = x.drop_duplicates()
    d = x.merge(occ_exp.rename("exp").reset_index(), on="onet", how="inner")                 # C12
    g = d.groupby("occ1990dd")["exp"]
    return g.mean(), len(occ_exp) - d["onet"].nunique()                                       # C13


# ---------- S8: full-time-equivalent workers, ACS 2019 ----------

def acs_fte(indir, S):
    a = pd.read_csv(path(indir, "acs"))
    need = ["AGE", "PERWT", "UHRSWORK", S["weeks_source"], S["acs_occ"]] + (["GQ"] if S["drop_institutional_gq"] else [])
    miss = [c for c in need if c not in a.columns]
    if miss:
        raise MissingInput(f"STOP: ACS file lacks {miss} (the 2019 ACS has WKSWORK2 only, not WKSWORK1)")
    a = a[(a["AGE"] >= S["age_min"]) & (a["AGE"] <= S["age_max"])]                           # C19
    if S["drop_institutional_gq"]:
        a = a[a["GQ"] != 3]
    if S["weeks_source"] == "WKSWORK2":
        weeks = a["WKSWORK2"].map(WKSWORK2_MID).fillna(0.0)                                   # C18
    else:
        weeks = a["WKSWORK1"].fillna(0.0)
    a = a.assign(fte=a["PERWT"] * a["UHRSWORK"].fillna(0) * weeks)
    a = a[a["fte"] > 0]
    x = pd.read_csv(path(indir, "occ_xwalk"), dtype=str)
    require_cols(x, [COLS["occ_xwalk_from"], COLS["occ_xwalk_to"]], "occ_xwalk", "names set in code/settings.py: COLS occ_xwalk_from, occ_xwalk_to")
    x = x.rename(columns={COLS["occ_xwalk_from"]: "occ", COLS["occ_xwalk_to"]: "occ1990dd"})[["occ", "occ1990dd"]]
    a = a.assign(occ=a[S["acs_occ"]].astype(str)).merge(x.drop_duplicates("occ"), on="occ", how="left")  # C20
    return a.groupby("occ1990dd")["fte"].sum(), a["fte"].sum()


# ---------- S9: highly exposed, share of FTE ----------

def share_highly_exposed(census_exp, fte_by_occ, fte_total, S, onet_exp=None):
    d = pd.DataFrame({"exp": census_exp}).join(fte_by_occ.rename("fte"), how="inner")
    d = d[d["fte"] > 0]                                                                       # C14
    if S["cutoff_level"] == "onet":
        base, w = onet_exp.values, None
    else:
        base, w = d["exp"].values, (d["fte"].values if S["cutoff_weighted"] else None)        # C15
    if w is None:
        mu, sd = base.mean(), base.std(ddof=S["sd_ddof"])                                     # C16
    else:
        mu = np.average(base, weights=w)
        sd = np.sqrt(np.average((base - mu) ** 2, weights=w))
    z = (d["exp"] - mu) / sd if sd > 0 else d["exp"] * 0
    hi = (z >= 1) if S["highly_rule"] == "z>=1" else ((z >= 1) & (z < 2))                    # C17
    den = d["fte"].sum() if S["denominator"] == "scored" else fte_total                       # C21
    return {"share": d.loc[hi, "fte"].sum() / den, "n_occ": len(d), "n_high": int(hi.sum()), "mean": mu, "sd": sd}


def run_chain(indir, embedder, S):
    tasks = load_tasks(indir, S)
    imp = load_importance(indir, S)
    patents = load_patents(indir, S)
    aipd = load_aipd(indir, S)
    units = tasks["unit"].drop_duplicates().tolist()
    mt = all_matches(units, patents, aipd, embedder, S)
    fte_by_occ, fte_total = acs_fte(indir, S)
    rows, counts = [], {"tasks": len(tasks), "units": len(units), "patents": len(patents),
                        "aipd_patents": len(aipd), "acs_fte_total": fte_total}
    for name, short in CATEGORIES:
        occ = cumulative_exposure(mt[short], tasks, imp, S)
        cen, dropped = to_census(occ, indir, S)
        r = share_highly_exposed(cen, fte_by_occ, fte_total, S, onet_exp=occ)
        r.update(technology=name, matches=len(mt[short]), onet_occ=len(occ), onet_not_in_xwalk=dropped)
        rows.append(r)
    return pd.DataFrame(rows), counts
