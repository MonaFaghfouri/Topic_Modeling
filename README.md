# Persian Digital Risk Discourse: Computational and Semantic Analysis

Research repository by **Mona Faghfouri Azar**. This project examines how Persian-language economic and environmental discourse is represented, organized, and measured in social media data. Topic modeling is one component of a broader computational social science workflow.

## Article and reproducibility

**How Detection Choices Shape Digital Risk Visibility: Evidence from Persian-Language Economic and Environmental Discourse** (research manuscript).

The article develops the **Semantic–Computational Mismatch Framework (SCMF)** to examine how computational detection choices shape the visibility of risk discourse. Its measurement audit separates detector outputs from human domain judgments, assesses independent validation, and treats linguistic mechanism tests as exploratory. Findings and their limitations are documented in the dedicated article resources.

**[Start with the article reproducibility package](risk_visibility_audit/README.md).** This is the authoritative entry point for the manuscript's code, current aggregate results, statistical sensitivity analyses, collection provenance and data-access requirements. The article package is separate from the general exploratory notebooks below.

## Research workflow and notebooks

| Research component | Methods | Resources |
|---|---|---|
| Lexical and probabilistic representation | LDA, TF-IDF, n-grams | [LDA](Topic_Modeling_LDA.ipynb) · [TF-IDF](Topic_Modeling_TF_IDF.ipynb) · [N-grams](Topic_Modeling_N_gram.ipynb) |
| Semantic representation | Word2Vec and contextual BERT embeddings | [Word2Vec](Topic_Modeling_Word2vec.ipynb) · [BERT](Topic_Modeling_Bert.ipynb) |
| Structural analysis | Concept relationships and semantic networks | [Graph analysis](Topic_Modeling_Graph.ipynb) |
| Temporal analysis | Changes and persistence in topic patterns | [Temporal modeling](Topic_Modeling_by_Time.ipynb) |
| Statistical comparison | Friedman and Nemenyi tests | [Model comparison](Friedman_Nemenyi.ipynb) |
| Risk measurement and validation | Detector comparisons, human annotation, independent validation, robustness and sensitivity analysis | [Article package](risk_visibility_audit/README.md) |

The exploratory notebooks demonstrate different analytical approaches; the dedicated article package specifies the analyses supporting the manuscript. Notebook paths are retained to preserve existing GitHub and Colab links.

## Semantic network visualizations

Illustrative structural visualizations of the two discourse domains are available in [figures/](figures/):

- [Economic discourse network](figures/Economic_Network_ORIGINAL_CONTENT_600dpi_600dpi_metadata.png)
- [Environmental discourse network](figures/Environmental_Network_ORIGINAL_CONTENT_600dpi_600dpi_metadata.png)

These networks complement the lexical and semantic exploration; the article does not infer population-level risk prevalence from network appearance alone.

## Reproduction and data access

For the manuscript, follow the [article execution guide](risk_visibility_audit/CURRENT_ANALYSIS_GUIDE.md) and download the [public reproducibility archive](risk_visibility_audit/Online_Resource_2_Q1_Final.zip). It contains scripts, pinned dependencies, aggregate tables and documentation. Restricted item-level analysis requires authorized research inputs; raw posts, account identifiers and individual annotations are not distributed in this repository.

For exploratory notebooks, open the relevant notebook from the table above in Jupyter or Colab and provide the required authorized data. The notebooks use Python and libraries such as pandas, NumPy, scikit-learn, Gensim, Transformers, NetworkX, SciPy and Matplotlib.

## Repository map

| Location | Purpose |
|---|---|
| [risk_visibility_audit/](risk_visibility_audit/) | Dedicated manuscript reproducibility resources |
| [figures/](figures/) | Semantic network visualizations |
| Root Jupyter notebooks | Exploratory lexical, semantic, structural, temporal and statistical studies |

## Author

**Mona Faghfouri Azar** — computational social science, Persian NLP, social media analytics and digital risk communication. [GitHub profile](https://github.com/MonaFaghfouri).

When using the article materials, cite the manuscript and identify the specific repository commit. No publication or acceptance status is implied by this repository.
