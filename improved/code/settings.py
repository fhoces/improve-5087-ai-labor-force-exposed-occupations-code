"""Every choice the report leaves open, with its place in the report (Sytsma and Sousa, RAND RR-A2655-1, 2023).
The C numbers are those of the note frozen before any run (listed in out/choices.tsv). Change a value here, or pass --set name=value to run_all.py."""

SETTINGS = {
    # C1, C2: the embedding model is passed in (run_all.py --embedder); these two only label it in out/choices.tsv.
    "embed_model": "BERT for Patents (Google); exact file not printed (pages 4, 8-9)",
    "task_pooling": "mean",            # mean | cls ; page 9 step 3 does not say how a sentence vector is taken
    "threshold": 0.80,                 # C3, page 10
    "max_matches": 200,                # C4, page 10
    "cap_stage": "after_any_ai",       # C5: after_any_ai | before | after_category ; pages 7 and 23
    "aipd_flag_prefix": "predict50_",  # C6: the AIPD's own 0.5 cut
    "patent_year": "grant",            # C7: grant | application ; page 7 "awarded"
    "patent_types": "all",             # C8: all | utility ; page 7 "the full set of all patents"
    "drop_withdrawn": True,            # C8
    "task_unit": "text",               # C9: text | task_id ; page 7 "almost 18,000 unique tasks"
    "importance_scale": "IM",          # C10, page 11
    "keep_suppressed": True,           # C10: ratings flagged Recommend Suppress = Y
    "census_agg": "mean",              # C13, footnote 10 (label only: the report allows no other)
    "cutoff_level": "occ1990dd",       # C14: occ1990dd | onet
    "cutoff_weighted": False,          # C15: plain or FTE-weighted mean and SD
    "sd_ddof": 1,                      # C16
    "highly_rule": "z>=1",             # C17: z>=1 | 1<=z<2 ; page 21 and Table 4 note
    "weeks_source": "WKSWORK2",        # C18: WKSWORK2 | WKSWORK1
    "age_min": 18, "age_max": 65,      # C19, page 21
    "drop_institutional_gq": False,    # C19
    "acs_occ": "OCC1990",              # C20
    "denominator": "scored",           # C21: scored | all
    "year_start": 1976, "year_end": 2019,  # C22, page 21
}

# Categories of the AI Patent Dataset (page 7) and the AIPD's short names for them.
CATEGORIES = [
    ("All patents", None),
    ("Computer vision", "vision"),
    ("Evolutionary computation", "evo"),
    ("AI hardware", "hardware"),
    ("Knowledge processing", "kr"),
    ("Machine learning", "ml"),
    ("NLP", "nlp"),
    ("Planning and control", "planning"),
    ("Speech recognition", "speech"),
]
MAIN_ROW = "Planning and control"

# File names and column names inside the inputs folder; change them to point at the real files.
FILES = {
    "tasks": "onet/Task Statements.txt",
    "ratings": "onet/Task Ratings.txt",
    "patents": "patentsview/g_patent.tsv",
    "applications": "patentsview/g_application.tsv",   # only for patent_year = application
    "aipd": "aipd/ai_model_predictions.csv",
    "onet_xwalk": "crosswalks/onet_occ1990dd.csv",
    "occ_xwalk": "crosswalks/occ1990_occ1990dd.csv",
    "acs": "acs/usa_2019.csv",
}
COLS = {
    "onet_xwalk_onet": "onetsoccode", "onet_xwalk_occ": "occ1990dd",
    "occ_xwalk_from": "occ", "occ_xwalk_to": "occ1990dd",
    "aipd_id": "doc_id", "aipd_is_patent": "flag_patent",
}
WKSWORK2_MID = {1: 7.0, 2: 20.0, 3: 33.0, 4: 43.5, 5: 48.5, 6: 51.0}   # C18, interval midpoints
