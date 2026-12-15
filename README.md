# Auditing ACOS and MEMD-ABSA

Reproducibility materials for “Auditing Version Consistency and Sample Overlap in Aspect-Based Sentiment Analysis Benchmarks: A Case Study of ACOS and MEMD-ABSA” by Huiqian Wang.

The audit covers 21 files at two fixed commits. The benchmarks share 3,252 exact laptop texts. Of the 816 Laptop-ACOS test texts, 554 occur in MEMD-ABSA laptop training. Using validation for fitting increases that count to 645. The classification comparison changes training size and composition as well as overlap.

## Check the reported scores without downloading data

Run commands from the repository root. Python 3.12 was used for the recorded five-seed runs. The score calculations and the file audit use only the Python standard library.

```sh
python scripts/check_results.py
```

This reads the archived JSON files in `runs/` and writes three CSVs to `generated/`. Compare the outputs to the corresponding files in `tables/`. The overlap subset has a mean paired macro-F1 difference of 0.12622 (sample SD 0.021020) and a mean accuracy difference of 0.06034 (sample SD 0.009582). Compute each difference within a seed using the four-decimal scores in the logs. The fixed-seed sampling batch has its own A and B baselines. In that batch, mean A′ macro-F1 minus B on the overlap subset is 0.08654.

## Recount the data

Obtain the original files from [ACOS at 45d179a](https://github.com/NUSTM/ACOS/tree/45d179a3dcc6a3dedd848d81b16f2552454805fe) and [MEMD-ABSA at 34dd1d9](https://github.com/NUSTM/MEMD-ABSA/tree/34dd1d96d716e076c6b3ac5cea35505a726155ba). Preserve the original bytes and line endings. Place the two checkouts under `data/` with these paths.

```text
data/ACOS/data/Restaurant-ACOS/
data/ACOS/data/Laptop-ACOS/
data/MEMD-ABSA/MEMD_ABSA_Dataset/{Books,Clothing,Hotel,Laptop,Restaurant}/
```

```sh
python scripts/verify_audit.py data --out generated
python scripts/audit_core.py
python scripts/structure_check.py
python scripts/quad_version_compare.py
python scripts/composition_audit.py
python scripts/same_input_check.py
python scripts/bert_multiseed.py --dry-run --draws 0
python scripts/bert_aprime.py --dry-run --draws 5
```

The first command checks 21 SHA-256 hashes and writes four CSVs. A hash discrepancy returns a nonzero exit code. Compare these CSVs with `tables/`. The remaining commands run the original audit logic or check the model inputs. They use `AUDIT_BASE` and `AUDIT_OUT` to override the default data and output folders. Some files in `audit_output/` retain their original Chinese headers and historical numbering. Their identifiers are mapped below. The two BERT split checks require neither model weights nor a GPU.

## Evidence by manuscript location

| Location | Files | Counting rule |
| --- | --- | --- |
| Table I | `tables/reported_vs_files.csv`, `tables/per_file_counts.csv` | File values minus paper values. The per-file extra count is raw minus within-record deduplicated quadruples. |
| Table II | `tables/dataset_summary.csv`, `audit_output/table4_duplicates_overlap.csv` | Additional occurrences of a text equal extra identical records plus extra annotation versions. |
| Table III | `tables/cross_benchmark.csv`, `audit_output/table5_cross_benchmark.csv` | Exact text matches and additional normalized matches are counted separately. |
| Section III-D | `tables/classification_counts.csv`, `tables/composition.csv` | Each raw labeled quadruple is one instance. The test set includes five repeated entries. |
| Table IV | `runs/seed_42.json` through `runs/seed_46.json`, matching logs, `tables/table_IV_*.csv` | Paired A minus B for each training seed. |
| Table S1 | `tables/dataset_summary.csv`, `audit_output/table3_by_dataset.csv` | Divide records with either implicit marker by all records in the domain. |
| Fig. S1 | `tables/shared_splits.csv`, `audit_output/table6_shared_split_combinations.csv` | Each text occupies one complete split-membership cell. |
| Table S2 | `runs/bert_aprime_results.json`, `tables/table_S2_sampling.csv`, `tables/composition.csv` | Training seed 42, sampling seeds 1000–1004. Composition rows Aprime_1 to Aprime_5 correspond to these seeds in order. |
| Table S3 | `runs/linear_scores.txt`, `scripts/size_control.py` | One NumPy draw, seed 42. The linear model uses IDF fitted on A for all conditions. |

`tables/per_file_differences.csv` gives within-file differences and available split-level record comparisons. Empty cells mean that a split-level paper count was not used. They do not imply zero. Paper totals are from references [2] and [3] in the manuscript. The repository contains no review-level text differences. Each original file's relative path and SHA-256 digest appear in `tables/per_file_counts.csv`. Category and polarity mappings are in `tables/mappings.csv`.

## Optional model runs

The five-seed environment is recorded in `runs/environment.json` and `runs/packages.txt`. The original runtime used an RTX 4080. Supply the matching bert-base-uncased checkpoint and tokenizer under `models/bert-base-uncased/`. Verify file hashes against `runs/input_hashes.txt`. The two historical data paths in this log refer to the MEMD-ABSA laptop training JSON and Laptop-ACOS test TSV above.

Run the following five-seed command once for each seed from 42 through 46, changing the value of `--seed`. Use a fresh output path for a new run because existing JSON results are reused. The other two commands run the separate sampling batch and linear comparison.

```sh
python scripts/bert_multiseed.py --check-ab --draws 0 --seed 42
python scripts/bert_aprime.py --check-ab --draws 5 --seed 42
python scripts/size_control.py
```

After generating all six JSON files, use `python scripts/check_results.py --source generated --out generated/summary`. The linear command prints results to standard output.

Runtime records and input hashes for the earlier sampling and linear runs are incomplete. Their archived scores support arithmetic checks. Instance-level predictions were not retained. A new training run may differ from the recorded scores. The matching rules do not detect paraphrase, synonym substitution or independent semantic reannotation.

## Scope of distribution

This package contains scripts, checksums, mappings, aggregate results and run logs. The source datasets, model weights and review text are excluded. Refer to each upstream project for its terms of use.

## License

The code in `scripts/` is released under the MIT License; see `LICENSE`.

The documentation, tables, aggregate results and run logs are released under the Creative Commons Attribution 4.0 International License (CC BY 4.0); see `LICENSE-CC-BY-4.0` or <https://creativecommons.org/licenses/by/4.0/>.

The excluded source datasets, model weights and review text remain under their upstream terms and are not covered by these licenses.
