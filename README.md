# Improvement of "Artificial Intelligence and the Labor Force: A Data-Driven Approach to Identifying Exposed Occupations" (Sytsma and Sousa)

RAND Corporation, research report RR-A2655-1, 2023.

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the report
by the census project, for the whole chain behind Table 4 (patent titles and O*NET tasks matched by a language model, exposure by occupation, and
the share of full-time-equivalent workers in highly exposed occupations), with tests on made-up files. Everything is in `improved/`. It holds none
of the authors' materials and no input data. The code was never run on the real inputs, so it gives no number of the study.

## Where to get the original materials

- **The report**: https://doi.org/10.7249/rra2655-1 (RAND study page https://www.rand.org/pubs/research_reports/RRA2655-1.html). The authors
  published no code and no data for it. Section 2 of the improvement report lists the places searched.
- **O*NET 27.0, August 2022** (public, CC BY 4.0): `Task Statements.txt` and `Task Ratings.txt` from
  https://www.onetcenter.org/dl_files/database/db_27_0_text/.
- **Granted patents, 1976 to 2021** (public): PatentsView bulk table `g_patent` (and `g_application` for the application-year switch),
  https://patentsview.org/download/data-download-tables.
- **AI Patent Dataset** (Giczy, Pairolero and Toole, 2022; public): Office of the Chief Economist of the US Patent and Trademark Office,
  https://www.uspto.gov/ip-policy/economic-research/research-datasets/artificial-intelligence-patent-dataset.
- **BERT for Patents** (public model weights released by Google): https://github.com/google/patents-public-data; a copy is on Hugging Face,
  https://huggingface.co/anferico/bert-for-patents.
- **Crosswalks**: occ1990 to occ1990dd, David Dorn, https://www.ddorn.net/data.htm. O*NET to occ1990dd: the report says it was provided by Webb
  (2019); where it is posted was not checked.
- **ACS 2019 one-year sample** (free registration): IPUMS USA, https://usa.ipums.org/usa/, variables YEAR, PERWT, AGE, GQ, OCC1990, UHRSWORK,
  WKSWORK2.

## Running

Python 3 with numpy and pandas. From `improved/`, with the public O*NET 27.0 `Task Statements.txt` in `inputs/onet27/`:

    python3 test/make_fake.py "inputs/onet27/Task Statements.txt" test/fake   # made-up inputs in the layout of the real files
    python3 test/run_tests.py                                                 # all checks, about a minute

On the real inputs (one folder laid out as in `code/settings.py`, and a local copy of the model; needs torch and transformers):

    BERT_MODEL=<model folder> python3 code/run_all.py <inputs folder> --embedder code/hf_embedder.py:embed
    python3 test/compare_table4.py out/table4.tsv

As written, the code cannot run at full size on an ordinary machine: section 7 of the report gives the sizes and what must change.
