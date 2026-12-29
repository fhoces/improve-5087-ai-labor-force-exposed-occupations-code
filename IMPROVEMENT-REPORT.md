# Improvement report: AI and the labor force, occupations exposed to AI patents (RAND)

| | |
|---|---|
| Study | Artificial Intelligence and the Labor Force: A Data-Driven Approach to Identifying Exposed Occupations |
| Authors | Tobias Sytsma and Éder M. Sousa, 2023 |
| Version used | RAND research report RR-A2655-1, 2023, 28 pages, https://doi.org/10.7249/rra2655-1 |
| Census score before | 3 of 7: method described in detail (patents matched to job tasks by a language model, turned into exposure by occupation and into a share of workers); no code or data published |
| Census score after | 4 of 7: code for the whole chain, written from the report and tested on made-up files; mark "our code, never run on the authors' data" |
| Date | 29 December 2026 |
| Done by | Claude Opus, under the census project's improvement protocol |
| Cost | 6.18 dollars at API list prices: 3.04 for the searches, the code and its checks and 3.14 for the second check and this repository |

## 1. Summary
The report describes each step from patent titles and job tasks to the share of workers in highly exposed occupations, but the authors published no code or data. This improvement adds code for the whole chain, from the embedding of patent titles and O*NET tasks to Table 4, with every setting the report leaves open as a named switch. The code was tested on made-up files with planted errors; it was never run on the real inputs, so it gives no number of the study.

## 2. What the authors published
The report only. No code, data or file of exposure scores was found.
- 25 December 2026 (the census project's first look): text of the report searched for repository and data links, none; GitHub, Zenodo and two web searches, nothing; the RAND study page, the companion visualization page, OSF and Harvard Dataverse refused automated requests.
- 29 December 2026: three GitHub repository searches (topic words, the authors' names, the model and O*NET), no results; a DataCite search for the study, no candidate.
- Pages that still need a look in an ordinary browser: https://www.rand.org/pubs/research_reports/RRA2655-1.html and https://www.rand.org/pubs/visualizations/DVA2655-1.html.

## 3. What was improved
`code/` holds the chain in Python, one step per function, in the order of the report.
- Matching (pages 8 to 10): patent titles and unique O*NET task statements are turned into vectors by an embedding function passed in as an argument. Cosine similarity is computed in chunks; a pair is a match at 0.80 or above; at most the 200 best matches are kept per task. The report's model, BERT for Patents, is not fetched or run here. A small adapter for it (`code/hf_embedder.py`) is included and was never run.
- Exposure (pages 11 and 12): for each occupation and year, 100 times each task's share of that year's matches, times the task's O*NET importance, summed over the occupation's tasks; then summed over years from 1976 to 2019. This is done for all patents and for each of the eight AI categories of the AI Patent Dataset.
- Census occupations (footnote 10): O*NET occupations are mapped to the occ1990dd classification and averaged when several map to one.
- Workers (page 21): ACS 2019 persons aged 18 to 65, weighted by the person weight times hours and weeks worked, summed by occupation.
- Table 4 (pages 21 and 23): an occupation is highly exposed when its cumulative exposure is at least one standard deviation above the average for that technology and year; the share is the full-time-equivalent workers in those occupations over the full-time-equivalent workers of all occupations that have an exposure score (a switch gives all workers aged 18 to 65 instead).
`test/` holds the generator of made-up files, a stand-in embedder, an independent reference written in plain loops, and the tests.

## 4. How it was checked
The checks were written by the builder, a Claude Opus agent, and extended at the second check by a separate Claude Opus agent; results are in `out/checks.txt`. 40 of 40 pass.
- Two checks on public data: the O*NET 27.0 task file has 17,992 unique task statements (the report: "almost 18,000", page 7), and 49.7 percent of tasks were last updated in 2018 or earlier (the report: "50 percent", page 6). Both support the August 2022 edition named on page 6. Both values were computed while looking at the file, before the settings were frozen, and the frozen note says so.
- A small case worked out by hand (four O*NET occupations, six patents, seven persons) gives the same share, mean and standard deviation as the code, to 12 decimals.
- On made-up inputs that look like the real files (a sample of real O*NET task statements; made-up ratings, about 9,900 patents, AI flags, crosswalks and 30,000 ACS persons), the code agrees with the independent reference on all nine Table 4 rows: the share, and the mean and standard deviation of exposure across occupations.
- Thirteen planted errors each make that comparison fail: an age filter of 16 to 64, the person weight alone, a wrong merge key for workers, a sum in place of the average across O*NET occupations, no scaling by year, no 200-match cap, a 0.75 threshold, all AI patents in place of one category, a cumulative sum to 2020, importance ignored, and (added at the second check) AI patent numbers joined without removing leading zeros, the relevance scale read as importance, and one total over all years in place of each year's total.
- On the made-up files only 3 of the 13 errors move the planning and control share. The share depends only on which of 20 census occupations cross the cut-off, so the other 10 are caught by the mean and standard deviation of exposure, which the comparison also checks.
- Every alternative of every switch runs and changes the result; a missing file, a missing embedding function, a weeks variable that the 2019 ACS does not have, or a column name that is not in the AI Patent Dataset or a crosswalk stops the run with a message naming the file and the column.
- A rerun from a clean copy gave identical made-up inputs, checks and outputs.
- A second check by a separate agent wrote its own version of the steps from the report and the frozen note before reading this code. On the made-up files it gave the same share, mean and standard deviation for all nine rows, to 10 digits. It found that a renamed column stopped the run with an unclear error, and added the clear stop and its tests; no number moved.
- Not done: no check against Table 4, since the real inputs were not used.

## 5. What it does not do
It does not reproduce Table 4 or any number of the report. The patent data, the AI Patent Dataset, the language model and the ACS extract were not obtained, and the code was never run on them. Numbers produced on made-up files mean nothing about the study. The adapter for the report's model was never run. The column names assumed for the AI Patent Dataset and the two crosswalks come from their documentation as recalled and were not checked against the files; they sit in one place in `code/settings.py` and can be changed there, and a name that is not in the file stops the run with that name.

## 6. Choices the paper does not state
Each is a switch in `code/settings.py`, with its default and the page of the report; the full list with reasons is in `out/choices.tsv`. The ones most likely to move Table 4:
- The exact model file and how one vector is taken per text (default: mean of the last layer's token vectors).
- Whether the 200-match cap applies before or after the AI patents are selected (default: the matching runs on the AI patents, then splits by category, after pages 7 and 23).
- Whether the average and standard deviation behind the cut-off are weighted by employment (default: not weighted), and over which occupations (default: census occupations with workers in 2019).
- The denominator of the share: page 21 says "the share of total employment" (default: workers in occupations with an exposure score; switch: all workers aged 18 to 65).
- Whether "highly exposed" in Table 4 includes the extremely exposed (default: yes, "at least one standard deviation", page 21).
- The O*NET release for importance: page 6 names August 2022 (27.0), page 11 says O*NET-26 (default: 27.0).
- How the fraction of full-time work is measured: the 2019 ACS gives weeks worked only in intervals (default: interval midpoints).
- The year of a patent (default: grant year), the patent types (default: all), and the treatment of task statements shared by several occupations (default: matched once).

## 7. How to get the data
- O*NET 27.0, Task Statements and Task Ratings: public, O*NET Resource Center. Task Statements was fetched (2.8 MB); Task Ratings (11.2 MB) was not.
- PatentsView granted patents (g_patent) and, for the application-year switch, g_application: public bulk downloads of the US Patent and Trademark Office.
- AI Patent Dataset (Giczy, Pairolero and Toole, 2022): public, Office of the Chief Economist of the US Patent and Trademark Office.
- BERT for Patents: public model weights released by Google (a copy is on Hugging Face).
- O*NET to occ1990dd crosswalk: the report says it "was provided by Webb (2019)" (note 10); where it is posted was not checked in this build. Dorn's occ1990 to occ1990dd crosswalk: posted by David Dorn.
- ACS 2019 one-year sample: IPUMS USA, free registration.

Route to level 5 or more, for whoever runs it later on a larger machine. The inputs appear to be public or free with a registration (the place of Webb's crosswalk was not checked), so the chain could run in full. The patent file holds about 8 million titles; the AI Patent Dataset holds roughly 13 million documents, patents and applications; the model is a BERT-large network of about 1.3 GB; the ACS 2019 extract with seven variables is about 3 million persons. These sizes are approximate and should be checked at download. Embedding 8 million titles with a BERT-large model takes a few GPU hours, or days on a laptop CPU. The vectors take about 33 GB in single precision (half that in half precision), so they should be written to disk and read in chunks. As written, the code cannot run at full size. It holds every title vector in memory in double precision (about 65 GB for 8 million titles of 1,024 numbers), and each chunk of 100,000 titles makes a block of similarities of about 14 GB against 18,000 tasks. A full run needs an embedder that writes its vectors to disk, normalisation chunk by chunk, and a smaller chunk. The comparison of 18,000 tasks with 8 million titles is about 10^14 multiply-adds: minutes on a GPU, many hours on a few CPU cores. A match of the 0.15 for planning and control would also depend on the switches above. A run should freeze them first and report other readings only after.

## 8. How to run it
Python 3 with numpy and pandas (tested with Python 3.11, numpy 1.26, pandas 2.2). The model adapter also needs torch and transformers.
From the folder `improved/`:
- Tests on made-up files: put the public O*NET 27.0 `Task Statements.txt` in `inputs/onet27/`, then `python3 test/make_fake.py "inputs/onet27/Task Statements.txt" test/fake` and `python3 test/run_tests.py`. The generator draws a sample of real task statements from that file and makes up everything else.
- On the real inputs: `python3 code/run_all.py <inputs folder> --embedder code/hf_embedder.py:embed`, with BERT_MODEL set to a local copy of the model; `--set name=value` changes a switch. Then `python3 test/compare_table4.py out/table4.tsv` compares the result with Table 4 under the census project's match rule.

## 9. Files
- `improved/code/`: the chain (`chain.py`), the switches (`settings.py`), the single command (`run_all.py`), the model adapter (`hf_embedder.py`).
- `improved/test/`: generator of made-up files, stand-in embedder, independent reference, tests, Table 4 targets and the comparison script.
- `improved/out/`: `checks.txt` (every check with its pair of numbers) and `choices.tsv` (every switch with its place in the report).
- `improved/inputs/SOURCES.tsv`: the public O*NET files, their addresses and the hash of the copy used. The files themselves are not included.
