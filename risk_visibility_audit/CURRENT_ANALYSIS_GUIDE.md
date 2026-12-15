# Current paper analysis and reproducibility
The completed semantic adjudication designated for the 15 December 2026 revision is the reference for every semantic benchmark and test. The original 500-post development reference and independent 1,650-post validation retain their respective targets. The public archive contains aggregate outputs and scripts; raw posts, individual labels, identities, and frozen sampling keys remain restricted.

## Public aggregate route
Install audit/requirements.txt; run `python public_aggregate.py . OUTPUT_DIRECTORY` from the extracted resource archive. This reproduces the temporal sensitivity tables and the reliability diagram from published aggregate inputs. The underlying item-level bootstrap and semantic tests require authorized data.

## Current semantic computation
Run `python semantic_reanalysis/reanalyze_with_sensitivity.py --gold GOLD_WORKBOOK --rater2 SECOND_RATING_WORKBOOK --initial DISAGREEMENT_TEMPLATE --adjudication COMPLETED_ADJUDICATION --corpus RETAINED_CORPUS --dictionary "AI_Society_Revised_Supplement(1).docx" --output PRIVATE_OUTPUT_DIRECTORY`.

Inputs: original 500 workbook (Sample_ID, متن توییت, برچسب مرجع نهایی, Coder_1, Coder_2); second-rater workbook (شناسه, متن اصلی, حوزه ریسک and the six feature-by-domain columns); initial and completed adjudication sheets (شناسه, متغیر, ارزیاب ۱, ارزیاب ۲, تصمیم نهایی داور); corpus (Username, Original Text); provided public dictionary-only Word table. The first rating is reconstructed from the recorded dispute rows and agreed second-rater codes. The script produces private final labels and aggregate results; publish only the aggregate CSVs. The reference version and checksums appear in Source_Manifest.csv. The reason counts reflect the documented 13 transitions.

S3: reference_transition.csv, human_agreement.csv, benchmark_dual_reference.csv, domain_paired.csv. S4: feature_coding_audit.csv, scmf_feature_tests.csv, scmf_composite_tests.csv, Semantic_Account_Reliability_Sensitivity.csv. All eight aggregate CSVs were independently reproduced on a second execution. Current results are the authoritative outputs for S3 and S4.

Other resources: S5/S6 use the original-label corpus model and its existing monthly and uncertainty outputs; S9 and main Table 5 use the frozen independent validation in independent/validate.py, documentation/monthly_design_audit.py, independent_diagnostics/independent_diagnostics.py. S11/S12 use extended_audit/extended_audit.py. The detailed input and execution guide documents earlier contextual and corpus-stage code; use the current semantic entry point above for semantic results. Earlier verification reports refer to the analyses as executed at their respective stages. Online Resource 3 is the proposed Persian semantic guide.

Institutional ethics determination remains pending. This archive is the current public reproducibility resource for the article; earlier corpus-stage scripts and results retain their distinct analytical roles.
