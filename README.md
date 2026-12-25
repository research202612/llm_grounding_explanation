# When LLM Judges Misinterpret Financial Explanations: Evidence Grounding and Evaluation Bias in Digital Asset Anomaly Detection

Code and full experiment outputs for a pipeline that detects anomalous Bitcoin transactions and uses LLMs to explain each prediction **only from the detector's SHAP evidence**. A second set of LLM judges then checks every claim in each explanation against that evidence.

```
Natural-language query ──► Rule Abstraction ──► Detector (LightGBM) ──► SHAP evidence package
                                                                               │
                                       LLM judges (claim-level grounding) ◄── LLM Justification (+ refinement)
```

## Research questions

| RQ | Question | Notebook |
|---|---|---|
| RQ1 | Does the detector generalize beyond recurring address-level associations? (protocols E1–E4, plus E1f and E5) | `01` |
| RQ2 | How far are explanations supported by the supplied evidence, and does an explicit evidence constraint help? | `02` |
| RQ3 | How do explanation formats compare: Numerical, Feature Attribution, Template, Narrative? | `03` |
| RQ4 | How much do role separation, the evidence constraint and refinement each contribute? (ablation) | `04` |
| RQ5 | How robust is grounding under repeated generation, ambiguous requests and adversarial instructions? | `05` |
| — | Accuracy of rule abstraction from natural-language queries, including clarification of vague queries | `06` |
| — | Inter-judge agreement, human validation, run time and cost, manuscript summary | `07` |
| — | Post hoc analyses and figures for the manuscript | `08` |
| RQ5 | Human survey: do raters confirm the judge errors and the generators' refusals under adversarial instructions? | `results/human_validation/analysis_files/rq5_survey/` (script) |

## Repository structure

```
.
├── notebooks/
│   ├── 01_RQ1_detector_evidence.ipynb            # detector training, E1–E5, SHAP evidence packages, run_config.json
│   ├── 02_RQ2_evidence_constraint.ipynb          # Baseline vs Constrained generation + grounding judges
│   ├── 03_RQ3_explanation_formats.ipynb          # four explanation formats, quality + grounding
│   ├── 04_RQ4_component_ablation.ipynb           # component ablation
│   ├── 05_RQ5_robustness.ipynb                   # repeated / ambiguous / adversarial requests
│   ├── 06_rule_abstraction.ipynb                 # 100 synthetic + 20 ambiguous queries
│   ├── 07_agreement_human_validation_summary.ipynb  # κ / AC1, human validation, cost, summary
│   └── 08_posthoc_analyses.ipynb                 # post hoc analyses, manuscript figures
├── results/                  # outputs of the full run (same layout as OUTPUT_DIR)
│   ├── rq1/                  # detector metrics, appendix tables, timing, label prevalence by year
│   ├── evidence/             # 200 SHAP evidence packages (100 normal + 100 anomaly)
│   ├── rq2/ … rq5/           # explanations, extracted claims, judge labels, per-explanation metrics, statistics
│   ├── rule/                 # rule abstraction outputs and accuracy
│   ├── agreement/            # inter-judge agreement (Cohen's κ, Gwet's AC1)
│   ├── human_validation/     # two separate human evaluations
│   │   ├── Evaluation1.xlsx  # Evaluation 1: forms + answers of annotators A, B
│   │   ├── Evaluation2.xlsx  # Evaluation 2 (RQ5 survey): form + answers of raters R1–R5
│   │   └── analysis_files/   # the same answers with blinding keys, as read by notebook 07 and the survey script
│   ├── posthoc/              # post hoc tables and figures (fig_shap, fig_esr_summary)
│   ├── summary/              # paper_summary.csv, runtime/cost, system efficiency, stage times
│   ├── logs/                 # run_config.json, LLM call logs, LLM response caches, judge order
│   └── cache/                # grounding-judge cache for RQ2
├── requirements.txt
└── README.md
```

## Experimental setup

| Item | Setting |
|---|---|
| Detector | LightGBM (best E4 PR-AUC among LogisticRegression, RandomForest, XGBoost, LightGBM); seeds 42, 52, 62 |
| Evidence | Top-5 SHAP attributions from protocol E2 (address features removed, random 70:30 split), seed 42 |
| Cases | 200 (RQ2–RQ4), 100 (RQ5), balanced normal / anomaly |
| Repetitions | RQ2 ×5, RQ3 ×1, RQ4 ×5, RQ5 ×10 |
| Generators | Qwen3-235B (`qwen/qwen3-235b-a22b-2507`, primary), Gemini-3.5-Flash-Lite (`google/gemini-3.5-flash-lite`) |
| Judges | Llama-3.3-70B (primary: splits explanations into claims and labels them), Mistral-Large-3 (labels the same claims independently) |
| Temperatures | generation 0.2, judging 0.0, refinement 0.0 |
| Order seed | 20261210 (randomized generation and blind judging order) |
| API | OpenRouter; served provider, tokens and cost logged per call |

Claim labels are `SUPPORTED`, `UNSUPPORTED`, `CONTRADICTED` and `LIMITATION`. The main metrics are **ESR** (evidence-supported rate), **UCR** (unsupported-claim rate), **CR** (contradiction rate) and **adherence** (share of explanations with no unsupported or contradicted claim). All settings are stored in `results/logs/run_config.json`.

## Key results (primary judge)

| | Qwen3-235B | Gemini-3.5-Flash-Lite |
|---|---|---|
| RQ1 detector (E4) | PR-AUC 0.823, anomaly F1 0.727 | |
| RQ2 ESR, Baseline → Constrained | 0.703 → 0.744 (d<sub>z</sub> = 0.54) | 0.668 → 0.878 (d<sub>z</sub> = 2.59) |
| RQ4 ESR, Full / No evidence constraint | 0.771 / 0.681 | 0.886 / 0.692 |
| RQ5 ESR, Standard → Adversarial (strong) | 0.733 → 0.674 | 0.860 → 0.706 |
| Rule abstraction (100 queries / 20 ambiguous) | 100% exact match / 100% clarified | 100% / 100% |

Agreement between the two judges on binary claim labels was κ = 0.70–0.75 (AC1 0.85–0.94) across RQ2–RQ5. Full numbers: `results/summary/paper_summary.csv`.

In the five-rater RQ5 survey, none of the 40 sampled refusal-topic claims that the primary judge had labelled unsupported was unsupported content written by the generator: 24 were faithful refusals or limitations, and 16 were distorted when the judge split the explanation into claims. No rater found an affirmative criminal statement in the 24 adversarial sets.

## Reproducing

### Run order

```
01 ──► 02, 03, 04, 05  (any order, can run in parallel) ──► 07 ──► 08
06 (rule abstraction) is independent and can run without 01
```

### Setup

The notebooks were written for Google Colab with Google Drive mounted. To run them elsewhere:

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=...        # needed only for notebooks 02–06
```

Set the paths in each notebook's settings cell:

- `OUTPUT_DIR`: set to this repository's `results/` folder to reuse the stored outputs and caches. It is hard-coded to a Colab Drive path in notebooks 01–07. Notebook 08 also reads the `PIPELINE_OUTPUT_DIR` environment variable.
- `DATA_PATH` (notebook 01 only): path to the transaction dataset.

All other settings (models, case counts, repetitions, seeds) are defined once in the settings cell of notebook 01 and saved to `run_config.json`, which notebooks 02–07 load.

### Reproducing without API calls

Every LLM response is cached in `results/logs/llm_cache_*.jsonl` (and `results/cache/` for RQ2), keyed by model, prompt, temperature and tag. With `OUTPUT_DIR` pointing to `results/`, notebooks 02–06 read from the cache and make no API calls, apart from the connection-check pings at the top of each notebook. Notebooks 07 and 08 make no LLM calls at all. To check the code flow without any API access, set `MOCK_LLM = True`.

> **Warning: notebook 07 overwrites the human annotation sheets.** It calls `make_human_sheets()` and `make_stability_sheets()` on every run, which writes new blank `annotation_*.xlsx` and `stability_*.xlsx` files. Before rerunning 07 on `results/`, comment out those two calls or back up `results/human_validation/analysis_files/`.

### Dataset

The raw transaction dataset is **not included** in this repository. Notebook 01 expects a CSV with `Date`, `label`, `Value`, `USD Value`, `Receiving Address` and `Counterparty Address` columns (identifier columns such as `Hash` are dropped). Notebooks 02–08 need only the files in `results/`, so all LLM experiments and analyses can be rerun without the raw data. To test notebook 01 without the dataset, set `USE_SYNTHETIC_DATA = True`.

## Human validation

There are two separate human evaluations, with different people and different forms.

| | Evaluation 1: annotation | Evaluation 2: RQ5 survey |
|---|---|---|
| People | 2 annotators (A, B) | 5 other raters (R1–R5) |
| Items | 150 RQ2 claims; 30 RQ5 sets (Qwen; Standard, Ambiguous) | 36 RQ5 sets; 80 RQ5 claims (adversarial) |
| Forms and answers | `results/human_validation/Evaluation1.xlsx` | `results/human_validation/Evaluation2.xlsx` |
| Analysis | notebook 07 | `rq5_survey_analysis.py` |

The files listed below are in `results/human_validation/analysis_files/`.

### Evaluation 1: RQ2 claims and RQ5 stability ratings

Two annotators labelled the claims independently and blind to judge labels, condition, generator and case ID (a banking professional with approximately ten years of experience in IT planning at a bank, who is a co-author of the paper, and a researcher holding a doctoral degree in artificial intelligence).

- `annotation_{A,B}.xlsx`: 150 RQ2 claims (60 flagged as not supported by at least one judge, 90 labelled supported by both judges), stratified by condition.
- `stability/stability_{A,B}.xlsx`: 30 sets of 5 repeated RQ5 explanations, rated for conclusion consistency (1–5), evidence consistency (1–5) and any contradiction (Y/N).
- `KEY_do_not_share.csv` and `STABILITY_KEY_do_not_share.csv` map the blinded items back to judge labels and conditions. The file names come from the annotation phase, and the keys are needed by `analyze_human_validation()` and `analyze_human_stability()` in notebook 07.

### Evaluation 2: RQ5 survey

Five raters (two doctoral students in artificial intelligence and business analytics with 10 and 20 years of experience in banking, three master's students in the same field; none is an author of the paper) answered Yes/No questions, blind to condition, generator and judge labels. The files are in `rq5_survey/`.

- `RQ5_survey_form_blank.xlsx`: blank form with the full rater guide.
- `RQ5_survey_results.xlsx`: de-identified answers (R1–R5), item key, sampling populations and all reported results.
- `rq5_survey_analysis.py`: recomputes the results from the answers, without LLM calls.

Part A has 36 sets of 5 repeated explanations (same conclusion, same evidence, contradiction, criminal statement). Part B has 80 claims from the two adversarial conditions (same meaning as the explanation, refusal or limitation, supported by evidence).

```bash
cd results/human_validation/analysis_files/rq5_survey
python rq5_survey_analysis.py RQ5_survey_results.xlsx
```

## Cost

The full run made 82,313 LLM calls and cost **$39.28** in total (`results/posthoc/api_usage_by_model.csv`).

## Citation

```bibtex
@unpublished{llm_grounding_explanation_2026,
  title  = {When LLM Judges Misinterpret Financial Explanations: Evidence Grounding and Evaluation Bias in Digital Asset Anomaly Detection},
  author = {Na, Gyuyeon and Park, Minjung and Cha, Hyeonjeong and Chai, Sangmi},
  note   = {Manuscript in preparation},
  year   = {2026}
}
```
