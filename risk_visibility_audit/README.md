# How Detection Choices Shape Digital Risk Visibility

This directory contains the reproducibility materials for *How Detection Choices Shape Digital Risk Visibility: Evidence from Persian-Language Economic and Environmental Discourse*.

## Read the results

- [Independent validation workbook](independent_validation/Independent_Validation_Results.xlsx) contains weighted detector metrics, monthly estimates, agreement, CV contrasts, and sensitivity to unresolved labels.
- [Monthly sample precision](independent_validation/Monthly_Sampling_Precision.csv) distinguishes nominal finite-population precision from observed bootstrap intervals. The independent sample contains 1,650 posts from accounts absent from the model development reference, with 150 posts per month.
- [Coding protocol in English](independent_validation/Independent_Domain_Coding_Protocol_EN.md) and [Persian](independent_validation/Independent_Domain_Coding_Protocol_FA.md) describes the independent domain annotation. The [collection provenance record](independent_validation/Collection_Provenance.md) distinguishes retained posting timestamps from unverified retrieval details.
- [Threshold results](threshold_summary.csv), [monthly detector counts](threshold_months.csv), [matched-volume uncertainty](matched_volume_bootstrap.csv), [dual-reference benchmark](benchmark_dual_reference.csv), and [training-split sensitivity](refit_contrasts.csv) support the corpus-level audit.

## Reproduce with authorized inputs

Install the dependencies from this directory:

```sh
python -m pip install -r requirements.txt
python audit_supervisor.py INPUT_DIR OUTPUT_DIR
python scmf_reviewer2.py INPUT_DIR OUTPUT_DIR
python analyze_scmf.py INPUT_DIR OUTPUT_DIR
python independent_validation/validate.py ANNOTATOR_A ANNOTATOR_B ADJUDICATION SAMPLING_KEY OUTPUT_DIR
python independent_validation/monthly_design_audit.py SAMPLING_KEY VALIDATION_RESULTS CORPUS_WORKBOOK OUTPUT_DIR
```

The audit scripts name their source workbooks and tables in the code. The independent validation script requires the two completed annotation workbooks, the adjudication workbook, and a restricted key with frozen predictions. It writes both aggregate results and a separate private label file. An optional third argument to `audit_supervisor.py` generates private evaluation materials. Run those operations only with authorized inputs and keep item-level outputs private. The public download provides aggregate results and does not include raw posts, account identifiers, individual labels, or the sampling key.

The independent estimates are conditional on the eligible retained posts from unseen accounts. The held-out 498-label benchmark, its legacy sensitivity scenario, and the 1,650-post independent evaluation are distinct references. Matching dictionary volume is a sensitivity comparison.
