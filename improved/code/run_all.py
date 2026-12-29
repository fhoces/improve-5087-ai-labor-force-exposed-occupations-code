"""One command for the whole chain:
    python3 code/run_all.py <inputs folder> --embedder <file.py>:<function> [--out <folder>] [--set name=value ...]
The embedder maps a list of texts to an array (one row per text). For the report's model see code/hf_embedder.py
(BERT for Patents; not fetched or run in this build). Without --embedder the run stops: no model is called by default."""
import argparse, importlib.util, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from settings import SETTINGS, MAIN_ROW
from chain import run_chain

PLACES = {
    "embed_model": "C1, pages 4 and 8-9", "task_pooling": "C2, page 9 step 3", "threshold": "C3, page 10",
    "max_matches": "C4, page 10", "cap_stage": "C5, pages 7 and 23", "aipd_flag_prefix": "C6, page 7",
    "patent_year": "C7, page 7", "patent_types": "C8, page 7", "drop_withdrawn": "C8", "task_unit": "C9, page 7",
    "importance_scale": "C10, page 11", "keep_suppressed": "C10", "census_agg": "C13, footnote 10",
    "cutoff_level": "C14, page 21", "cutoff_weighted": "C15, page 21 and Table 4 note", "sd_ddof": "C16",
    "highly_rule": "C17, page 21 and Table 4 note", "weeks_source": "C18, page 21", "age_min": "C19, page 21",
    "age_max": "C19, page 21", "drop_institutional_gq": "C19", "acs_occ": "C20, footnote 10",
    "denominator": "C21, page 21", "year_start": "C22, page 12", "year_end": "C22, page 21",
}


def load_embedder(spec):
    if not spec:
        raise SystemExit("STOP: no --embedder given. The chain needs an embedding function (file.py:function); "
                         "it calls no model by itself.")
    f, _, fn = spec.rpartition(":")
    if not os.path.exists(f):
        raise SystemExit(f"STOP: embedder file missing: {f}")
    sp = importlib.util.spec_from_file_location("embedder_mod", f)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return getattr(mod, fn)


def parse_set(items, S):
    for it in items or []:
        k, _, v = it.partition("=")
        if k not in S:
            raise SystemExit(f"STOP: unknown setting {k}")
        old = S[k]
        S[k] = (v == "True") if isinstance(old, bool) else type(old)(v)
    return S


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("--embedder")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out"))
    ap.add_argument("--set", nargs="*")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.inputs):
        raise SystemExit(f"STOP: inputs folder missing: {a.inputs}")
    S = parse_set(a.set, dict(SETTINGS))
    emb = load_embedder(a.embedder)
    table, counts = run_chain(a.inputs, emb, S)
    os.makedirs(a.out, exist_ok=True)
    cols = ["technology", "share", "n_high", "n_occ", "mean", "sd", "matches", "onet_occ", "onet_not_in_xwalk"]
    table[cols].to_csv(os.path.join(a.out, "table4.tsv"), sep="\t", index=False, float_format="%.10g")
    pd.DataFrame([(k, S[k], PLACES.get(k, "")) for k in S], columns=["choice", "value", "place"]).to_csv(
        os.path.join(a.out, "choices.tsv"), sep="\t", index=False)
    pd.Series(counts).to_csv(os.path.join(a.out, "counts.tsv"), sep="\t", header=False)
    main_share = float(table.loc[table["technology"] == MAIN_ROW, "share"].iloc[0])
    with open(os.path.join(a.out, "main.txt"), "w") as fh:
        fh.write(f"{MAIN_ROW}, share of FTE workers 18-65 in highly exposed occupations, {S['year_end']}: {main_share:.6f}\n")
    return table, S


if __name__ == "__main__":
    t, _ = main()
    print(t[["technology", "share", "n_high", "n_occ"]].to_string(index=False))
