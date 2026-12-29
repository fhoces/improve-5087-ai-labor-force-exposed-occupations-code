"""Independent reference for the default settings, written from the note frozen before any run, in plain loops with the csv module.
It does not import code/. Returns {technology: (share, mean, sd of census-occupation exposure)}."""
import csv, math, re
import numpy as np

CATS = [("All patents", None), ("Computer vision", "vision"), ("Evolutionary computation", "evo"),
        ("AI hardware", "hardware"), ("Knowledge processing", "kr"), ("Machine learning", "ml"), ("NLP", "nlp"),
        ("Planning and control", "planning"), ("Speech recognition", "speech")]
MID = {"1": 7.0, "2": 20.0, "3": 33.0, "4": 43.5, "5": 48.5, "6": 51.0}


def rd(path, delim):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=delim))


def pid(s):
    s = s.strip().upper()
    m = re.match(r"^([A-Z]*)0*(\d+)$", s)
    return m.group(1) + m.group(2) if m else s


def reference(d, embed):
    tasks = rd(d + "/onet/Task Statements.txt", "\t")
    units = []
    seen = set()
    for t in tasks:
        u = t["Task"].strip()
        if u not in seen:
            seen.add(u); units.append(u)
    imp = {}
    for r in rd(d + "/onet/Task Ratings.txt", "\t"):
        if r["Scale ID"] == "IM" and (r["O*NET-SOC Code"], r["Task ID"]) not in imp:
            imp[(r["O*NET-SOC Code"], r["Task ID"])] = float(r["Data Value"])
    pats = [p for p in rd(d + "/patentsview/g_patent.tsv", "\t") if p["withdrawn"] != "1" and p["patent_title"]]
    flags = {}
    for a in rd(d + "/aipd/ai_model_predictions.csv", ","):
        if a["flag_patent"] == "1" and pid(a["doc_id"]) not in flags:
            flags[pid(a["doc_id"])] = {c: a["predict50_" + c] == "1" for _, c in CATS[1:]}
    pf = [flags.get(pid(p["patent_id"]), {}) for p in pats]
    year = [int(p["patent_date"][:4]) for p in pats]

    def unit(x):
        x = np.asarray(x, float)
        n = np.linalg.norm(x, axis=1, keepdims=True); n[n == 0] = 1
        return x / n
    sim = unit(embed(units)) @ unit(embed([p["patent_title"] for p in pats])).T

    def top(allowed):
        res = {}
        for i, u in enumerate(units):
            cand = [(-sim[i, j], j) for j in range(len(pats)) if allowed[j] and sim[i, j] >= 0.80]
            cand.sort()
            res[u] = [j for _, j in cand[:200]]
        return res
    m_all = top([True] * len(pats))
    m_ai = top([any(f.values()) for f in pf])

    xw = {}
    for r in rd(d + "/crosswalks/onet_occ1990dd.csv", ","):
        xw.setdefault(r["onetsoccode"], set()).add(r["occ1990dd"])
    oxw = {}
    for r in rd(d + "/crosswalks/occ1990_occ1990dd.csv", ","):
        oxw.setdefault(r["occ"], r["occ1990dd"])
    fte = {}
    for r in rd(d + "/acs/usa_2019.csv", ","):
        if 18 <= int(r["AGE"]) <= 65:
            w = float(r["PERWT"]) * float(r["UHRSWORK"] or 0) * MID.get(r["WKSWORK2"], 0.0)
            if w > 0 and r["OCC1990"] in oxw:
                fte[oxw[r["OCC1990"]]] = fte.get(oxw[r["OCC1990"]], 0.0) + w

    out = {}
    for name, c in CATS:
        mm = m_all if c is None else {u: [j for j in js if pf[j].get(c)] for u, js in m_ai.items()}
        n = {}
        for u, js in mm.items():
            for j in js:
                if 1976 <= year[j] <= 2019:
                    n[(u, year[j])] = n.get((u, year[j]), 0) + 1
        D = {}
        for (u, y), k in n.items():
            D[y] = D.get(y, 0) + k
        C = {}
        for (u, y), k in n.items():
            C[u] = C.get(u, 0.0) + 100.0 * k / D[y]
        occ, rated = {}, {}
        for t in tasks:
            o = t["O*NET-SOC Code"]
            v = imp.get((o, t["Task ID"]))
            rated[o] = rated.get(o, False) or v is not None
            occ[o] = occ.get(o, 0.0) + (v or 0.0) * C.get(t["Task"].strip(), 0.0)
        cen = {}
        for o, e in occ.items():
            if rated[o]:
                for dd in xw.get(o, ()):
                    cen.setdefault(dd, []).append(e)
        rows = [(sum(v) / len(v), fte[dd]) for dd, v in cen.items() if fte.get(dd, 0) > 0]
        mu = sum(e for e, _ in rows) / len(rows)
        sd = math.sqrt(sum((e - mu) ** 2 for e, _ in rows) / (len(rows) - 1))
        hi = sum(f for e, f in rows if sd > 0 and (e - mu) / sd >= 1)
        out[name] = (hi / sum(f for _, f in rows), mu, sd)
    return out
