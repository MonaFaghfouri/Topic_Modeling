# How Detection Choices Shape Digital Risk Visibility

Reproducibility materials for *How Detection Choices Shape Digital Risk Visibility: Evidence from Persian-Language Economic and Environmental Discourse* (manuscript revision dated 15 December 2026).

## Current article resources

- [Online Resource 2: current public reproducibility archive](Online_Resource_2_Q1_Final.zip): analysis scripts, pinned dependencies, data provenance, independent validation, and aggregate results.
- [Current analysis guide](CURRENT_ANALYSIS_GUIDE.md): authoritative result-to-script map and restricted input requirements.
- [Semantic robustness workbook](Final_Semantic_Robustness_Results.xlsx) and [account/reliability sensitivity results](Semantic_Account_Reliability_Sensitivity.csv).
- [Collection provenance](Collection_Provenance.md): author-reported collection dates, query construction, rate limits, record counts, and coverage limitations.
- [Proposed semantic coding guide](Online_Resource_3_Semantic_Guide.pdf): proposed manual, not evidence of historical adherence.
- [Independent validation](independent_validation/Independent_Validation_Results.xlsx): 1,650 posts (150 per month) sampled from eligible accounts absent from the model-development reference. See the [English](independent_validation/Independent_Domain_Coding_Protocol_EN.md) and [Persian](independent_validation/Independent_Domain_Coding_Protocol_FA.md) domain-coding protocols and [monthly precision](independent_validation/Monthly_Sampling_Precision.csv).

## Interpretation

The Semantic–Computational Mismatch Framework (SCMF) treats detector-dependent visibility as a measurement problem. The semantic analysis distinguishes human domain judgments from expressive features. The 500-post development reference, the semantic adjudication analysis, and independent validation estimate distinct targets.

The exploratory account-cluster score test retains 6 of 55 individual-feature associations after within-family BH correction, but 0 of 10 composite associations. Restricting to concordant codes or features with kappa at least 0.60 leaves no cluster-adjusted associations after multiple-testing correction. These results do not establish specific linguistic mechanisms; they bound theoretical claims. The independent evaluation remains separate.

## Reproduce

Download and extract Online Resource 2, then in the extracted directory:

```sh
python -m pip install -r audit/requirements.txt
python public_aggregate.py . OUTPUT_DIRECTORY
```

This regenerates selected temporal sensitivity summaries and a reliability plot from aggregate inputs. Item-level computations require authorized restricted input workbooks; follow CURRENT_ANALYSIS_GUIDE.md inside the archive. The current semantic script is semantic_reanalysis/reanalyze_with_sensitivity.py. Eight semantic aggregate CSVs were reproduced on a second execution.

Earlier corpus-level scripts and results remain available for their corresponding analyses. The current archive is authoritative for the semantic benchmark and sensitivity results. Raw posts, account identities, item-level labels and frozen sampling keys are not published. Institutional ethics determination remains pending.
