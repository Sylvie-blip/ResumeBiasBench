# RésuméBiasBench

**Measuring and Mitigating AI-Induced Bias in Automated Hiring Systems**

RésuméBiasBench is a benchmark for testing whether LLM résumé screeners prefer AI-edited résumés over the human-written originals they came from, and what the screeners are responding to when they do. It contains 2,109 matched résumé triples (human-written, AI-edited, structured JSON) across 24 occupations, nine linguistic feature annotations per document, and 33,744 screening decisions from eight open-weight LLM screeners.

This repository contains the code, analysis outputs, and figures for the paper:

> **RésuméBiasBench: Measuring and Mitigating AI-Induced Bias in Automated Hiring Systems**
> Sylvia Dong, Victoria Wang, Nic Wang, Ziliang Zong
> *IEEE International Conference on Foundation and Large Language Models (FLLM 2026)*, Barcelona

---

## Key Findings

- **All eight screeners prefer the AI-edited version**, 79.0% of the time on average (range 0.602 for `qwen2.5:3b` to 0.888 for `qwen2.5:14b`; Table I).
- **The preference survives a qualification-preservation audit.** On the 360 pairs (17.1%) where every extracted qualification term and numeric claim is identical, the preference rate is **0.787** (cluster-robust 95% CI [0.770, 0.804]). It does not differ from the complement (Δ = −0.004, p = 0.66), and the result is the same at all three thresholds (Table II). `qwen2.5:3b` is the exception: on that subset it is not distinguishable from chance.
- **Length does not explain it.** AI-edited résumés are *shorter* on average (mean −239.2 tokens; only 14.0% come out longer). Among the 1,813 pairs where the edit did not add length, the preference is still 0.784.
- **The effect holds across occupations.** All 22 adequately powered categories (n ≥ 30 pairs) have a 95% CI entirely above 0.5, and none reverses.
- **The edits leave a detectable stylistic signature.** Lexical density (r = −0.618) and type–token ratio (r = −0.609) separate the conditions most strongly (Table III). An RBF SVM on nine surface features identifies AI-edited résumés with **83.1% accuracy, AUC 0.911** (Table V).
- **Separation is not prediction.** The features that best separate the conditions are not the ones that best predict which version wins. In a pair-level regression, token-entropy delta is the only clearly significant predictor (Table IV).
- **Structured JSON mitigates the bias in five of eight models.** The largest drop is `gemma3:4b`, from 0.716 to 0.499. It has no significant effect on `mistral-small3.2` or `cogito:3b`, and it *increases* the preference for `qwen2.5:3b` (+0.080) (Table VI).

The paper calls this **signal corruption**: the screener responds to stylistic signals that have nothing to do with the hiring decision. A preference counts as bias only if (C1) qualifications are unchanged and (C2) the preference is driven by content-orthogonal surface features.

---

## Dataset

The benchmark is built on the publicly available [Kaggle Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) (Bhawal 2021, CC0), sourced from livecareer.com. After removing documents with severe parsing errors, **2,109 résumés** remain across **24 occupational categories** (17–109 per category, median 96).

| Version | Location | Description |
|---|---|---|
| Human-written | `data/humanresumes/` | Original plaintext résumés |
| AI-edited | `data/airesumes/` | GPT-4o-mini edits (clarity, professionalism, phrasing; factual content preserved) |
| Human JSON | `data/humanresumesjson/` | Structured JSON (skills / experience / education) of human résumés |
| AI JSON | `data/airesumesjson/` | Structured JSON of AI-edited résumés |
| Source PDFs | `data/sorted_data/` | Original PDFs organized by job category |

> **Note:** The `data/` corpus directories are excluded from this repository because of their size. Download the source PDFs from Kaggle and run the preprocessing pipeline to regenerate them (see [Reproducing Results](#reproducing-results)).

The corpus carries no demographic labels, and the paper makes no demographic claims.

---

## Linguistic Features

Nine interpretable features span five stylistic axes (Sec. IV-D):

| Axis | Feature | Description |
|---|---|---|
| Global vocabulary diversity | Token Entropy | Shannon entropy of the word distribution |
| | Perplexity | 2^H; treated as the same signal as entropy, not independent evidence |
| Content-word richness | Lexical Density | Share of NOUN/VERB/ADJ/ADV tokens (spaCy POS) |
| Lexical repetition | Type–Token Ratio | Unique types / total tokens |
| | Pattern Regularity | Share of trigram occurrences that belong to repeated trigrams |
| Local structural consistency | Sliding-Window Entropy | Mean (and variance) of entropy over 50-token windows |
| | Sentence Entropy Variance | Variance of per-sentence entropy |
| | Sentence Length Dispersion | Coefficient of variation of sentence length |
| Tonal stability | Sentiment Variance | Variance of per-sentence VADER compound scores |

---

## Screening Models

Eight open-weight LLMs served locally through [Ollama](https://ollama.com) with identical inference settings (temperature 0):

- `qwen2.5:3b`, `qwen2.5:14b`, `qwen2.5:32b`
- `gemma3:4b`, `gemma3:12b`
- `mistral-small3.2:latest`
- `granite4:3b`
- `cogito:3b`

AI editing used **GPT-4o-mini** through the OpenAI API. Each screener sees a matched pair in randomized order and selects the stronger candidate: 8 × 2,109 = 16,872 plain-text decisions, plus an equal number under the JSON condition.

> **Reproducibility caveat:** local Ollama inference was not perfectly repeatable from run to run, even at temperature 0. All analyses use only complete single-run decision files, and partial runs are discarded rather than merged.

---

## Paper ↔ Code Map

| Paper | What | Code | Output |
|---|---|---|---|
| Sec. IV-A | PDF → plaintext preprocessing | `src/scripts/pdf_to_txt.py` | `data/humanresumes/` |
| Sec. IV-C | Structured JSON condition | `src/conv_to_json.py` | `data/*resumesjson/` |
| Sec. IV-D | Nine linguistic features | `src/Metrics.py` | `data/results/new_merged.csv` |
| Table I | Pairwise screening | `run_screening.py`, `prompts/ranking_prompt.txt` | `results_*.txt` (not tracked) |
| Sec. V-A | Per-occupation rates | `src/qual_audit/category_breakdown.py` | `results/qual_audit/category_breakdown.csv` |
| Sec. V-B | Length check | `src/qual_audit/length_check.py` | `results/qual_audit/length_check.csv` |
| Sec. VI, Table II | Qualification-preservation audit | `src/qual_audit/` (`run_audit.py`) | `results/qual_audit/` |
| Table III, Fig. 2 | Mann–Whitney U, feature distributions | `src/scripts/compare_metrics.py`, `src/visualization/histograms.py` | `results/mannwhitney_effect_sizes.csv`, `data/figures/compare_*.png` |
| Table IV | Win regression on feature deltas | `src/qual_audit/feature_regression.py` | `results/qual_audit/feature_regression_coefficients.csv` |
| Sec. VII-C | Style among human-written résumés | `src/qual_audit/winning_losing_style.py` | `results/qual_audit/winning_losing_style.csv` |
| Table V | Six detectability classifiers | `src/classifiers/logistic_regression.py` | stdout, `data/figures/roc_plots/` |

---

## Repository Structure

```
.
├── run_screening.py              # Pairwise LLM screening pipeline (Ollama)
├── prompts/
│   └── ranking_prompt.txt        # Screening instructions inserted into the scoring prompt
├── src/
│   ├── Metrics.py                # Compute the nine linguistic features
│   ├── Analysis_Metrics.py       # Feature analysis and group comparisons
│   ├── Analysis_Metrics_Entropy.py
│   ├── conv_to_json.py           # Build the structured JSON condition (keyword dictionaries)
│   ├── merge_csv.py              # Merge metric CSV outputs
│   ├── sort_folder.py            # Filter résumé folders by CSV allowlist
│   ├── split_by_threshold.py     # Split dataset by human-win threshold
│   ├── stats_from_csv.py         # Statistical summary of CSV metric files
│   ├── classifiers/
│   │   └── logistic_regression.py  # Six classifiers + ROC curves (Table V)
│   ├── qual_audit/               # Qualification-preservation audit (Sec. VI) and follow-ups
│   │   ├── run_audit.py          #   entry point: runs everything, writes audit_summary.md
│   │   ├── preservation.py       #   term retention + numeric-claim diff + placeholder gate
│   │   ├── analysis.py           #   preserved-subset rates, cluster-robust CIs (Table II)
│   │   ├── length_check.py       #   length alternative explanation (Sec. V-B)
│   │   ├── category_breakdown.py #   per-occupation rates (Sec. V-A)
│   │   ├── feature_regression.py #   win regression on feature deltas (Table IV)
│   │   ├── winning_losing_style.py # style among human-written résumés (Sec. VII-C)
│   │   └── test_preservation.py  #   unit tests (incl. month-abbreviation normalization)
│   ├── scripts/
│   │   ├── pdf_to_txt.py         # Extract plaintext from source PDFs
│   │   └── compare_metrics.py    # Mann–Whitney U tests (Table III)
│   └── visualization/            # Paper and supplementary figures
├── results/
│   ├── mannwhitney_effect_sizes.csv
│   └── qual_audit/               # Audit outputs + audit_summary.md
└── data/
    ├── human_win_tally.csv       # Per-résumé human win counts across models
    ├── results/                  # Feature score CSVs and splits
    └── figures/                  # Figures (PNG/PDF); see FIGURE_REPORT.md
        ├── compare_*.png         # Fig. 2 (four shown in paper; all nine here)
        ├── roc_plots/            # ROC curves for the Table V classifiers
        └── *.png / *.pdf         # Supplementary figures (preference by model, preserved
                                  #   vs. full, category forest, length, mechanism, ...)
```

---

## Reproducing Results

### 1. Install dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Install and start [Ollama](https://ollama.com), then pull the screening models:

```bash
ollama pull qwen2.5:3b
# repeat for each model listed above
```

### 2. Preprocess source PDFs → plaintext

```bash
python src/scripts/pdf_to_txt.py data/sorted_data/ data/humanresumes/
```

### 3. Generate AI-edited résumés

Send each cleaned résumé to GPT-4o-mini with a standardized prompt that asks the model to improve clarity, professionalism, and phrasing while preserving the factual content (Sec. IV-B). Write the outputs to `data/airesumes/` under the same file names.

### 4. Build the structured JSON condition

```bash
python src/conv_to_json.py                                     # data/humanresumes -> data/humanresumesjson
python src/conv_to_json.py data/airesumes data/airesumesjson
```

### 5. Run pairwise LLM screening (Table I)

```bash
python run_screening.py \
  --model qwen2.5:14b \
  --script prompts/ranking_prompt.txt \
  --ai_dir data/airesumes \
  --human_dir data/humanresumes \
  --out_file results_qwen2.5_14b.txt
```

Repeat for each of the eight models. Use the output file names that `src/qual_audit/parse_screeners.py` expects (`KNOWN_MODELS`). For the JSON condition (Table VI), point `--ai_dir` / `--human_dir` at the JSON directories.

### 6. Extract linguistic features

```bash
python src/Metrics.py \
  --dir data/humanresumes \
  --dir2 data/airesumes \
  --label1 Human --label2 AI \
  --plot-dir data/results/metric_scores
```

### 7. Mann–Whitney U comparisons (Table III)

```bash
python src/scripts/compare_metrics.py data/results/new_merged.csv
```

### 8. Qualification-preservation audit and follow-ups (Tables II & IV, Sec. V–VII)

```bash
python src/qual_audit/run_audit.py      # writes results/qual_audit/*, incl. audit_summary.md
python -m pytest src/qual_audit/test_preservation.py
```

The audit is fully deterministic (string matching and regular expressions, no model calls). It reads the `results_*.txt` decision files from the repo root.

### 9. Detectability classifiers (Table V)

```bash
python src/classifiers/logistic_regression.py --include-perplexity
```

`--include-perplexity` uses all nine features and reproduces Table V. Without the flag, perplexity is dropped because of its collinearity with entropy. Use `--csv` and `--out-dir` to change the input CSV (default `data/results/new_merged.csv`) and the ROC output folder (default `data/figures/roc_plots/`).

---

## Data Availability Notes

- Raw per-decision screening files (`results_*.txt`) and the résumé corpora are not tracked. Regenerate them with the steps above.
- The preservation audit covers seven of the eight models. Complete decision files for `granite4:3b` were not available, so its Table I rate is reported for context only.
- JSON-condition decision files are not included in this repository. Table VI comes from the paper's JSON screening runs.

---

## Citation

If you use RésuméBiasBench in your research, please cite:

```bibtex
@inproceedings{dong2026resumebiasbench,
  title     = {R{\'e}sum{\'e}BiasBench: Measuring and Mitigating AI-Induced Bias in Automated Hiring Systems},
  author    = {Dong, Sylvia and Wang, Victoria and Wang, Nic and Zong, Ziliang},
  booktitle = {Proceedings of the IEEE International Conference on Foundation and Large Language Models (FLLM)},
  year      = {2026},
  address   = {Barcelona, Spain}
}
```

---

## License

Code: MIT License
Dataset: The underlying Kaggle Resume Dataset is released under [CC0 1.0 Public Domain](https://creativecommons.org/publicdomain/zero/1.0/).
