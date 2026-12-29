# Artificial Intelligence and the Labor Force (Sytsma and Sousa, RAND, 2023): code written from the report

The report and how this code was checked: [../IMPROVEMENT-REPORT.md](../IMPROVEMENT-REPORT.md).

- `code/chain.py`: the chain, one function per step of the report (tasks and patents, embeddings and matching, exposure by occupation and year,
  census occupations, full-time-equivalent workers, highly exposed share).
- `code/settings.py`: every choice the report leaves open, as a named switch with its page; file and column names of the inputs.
- `code/run_all.py`: one command for the whole chain; writes `out/table4.tsv`, `out/choices.tsv`, `out/counts.tsv` and `out/main.txt`.
- `code/hf_embedder.py`: adapter for the report's model (BERT for Patents). Never run in this build.
- `test/make_fake.py`: made-up inputs with the real column names (a sample of real O*NET task statements, everything else made up).
- `test/standin_embedder.py`: a hashed bag of words used in place of the model in the tests. Not a model of meaning.
- `test/reference.py`: an independent version of the chain in plain loops, for the default settings.
- `test/run_tests.py`: all checks, written to `out/checks.txt` and `test/RESULTS.txt`.
- `test/targets.tsv`, `test/compare_table4.py`: the printed Table 4 and the comparison for a run on the real inputs.
