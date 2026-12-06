# An Explainable Agentic Workflow for Confidence Gated Human in the Loop Scientific Literature Screening

This repository contains the dataset, n8n workflow configuration, raw model experimental outputs, stratified explanation audit sample, and Python evaluation scripts for the proof-of-concept paper:

> **An Explainable Agentic Workflow for Confidence Gated Human in the Loop Scientific Literature Screening**  
> Mohammed Mehedi Masum and Mahfuzulhoq Chowdhury  
> Department of Computer Science and Engineering, Chittagong University of Engineering and Technology (CUET), Bangladesh.

---

## Repository Structure

- `Dataset Annotated by the First Author.csv`: Ground-truth labels from primary annotation (100 papers).
- `Dataset Annotated by the Supervisor.csv`: Independent second-reviewer annotations for inter-rater reliability ($\kappa = 0.8799$, 94% agreement; 6 disagreements resolved by consensus).
- `explainability_sample_50.csv`: Stratified random sample of 50 GPT-5-mini explanations (25 consensus Include, 25 consensus Exclude; seed 42) with scripted criterion-level audit indicators.
- `Full workflow.json`: Exported n8n workflow (sanitized for deployment).
- `requirements.txt`: Python package requirements.
- `experiments/`: Raw prediction and confidence CSVs for all experimental runs ($\tau \in \{0.60, 0.75, 0.90\}$) for Llama-3.1-8B-Instant and GPT-5-mini.
- `scripts/`:
  - `evaluate_thresholds.py`: Evaluates the fixed canonical predictions across thresholds ($\tau \in [0.60, 0.95]$), computing score-based deferrals, parse failures, coverage, and selective accuracy (reproduces Table 2).
  - `compute_statistics.py`: Calculates Brier scores, Expected Calibration Error (ECE), paired exact McNemar's tests, and 95% bootstrap confidence intervals.
  - `audit_explainability.py`: Reproduces the stratified 50-paper sampling (seed 42) and keyword/regex structural audit of GPT-5-mini rationales (`explainability_sample_50.csv`).
  - `plot_figures.py`: Generates the post-HITL confusion matrices (Figure 2), offline threshold deferral and selective-accuracy curves with matched-coverage random-referral baselines (Figure 3), and the empirically tested configurations comparison plot with 95% bootstrap CIs (Figure 4).

---

## Setup and Reproduction

### 1. Requirements

Install dependencies via pip:

```bash
pip install -r requirements.txt
```

### 2. Run Evaluation, Audit, and Plotting Scripts

From the repository root:

```bash
# Reproduce Table 2 (Offline threshold sweep and selective accuracy)
python scripts/evaluate_thresholds.py

# Compute operational confidence diagnostics (Brier, ECE), McNemar tests, and bootstrap CIs
python scripts/compute_statistics.py

# Reproduce the 50-paper stratified explanation structural audit
python scripts/audit_explainability.py

# Generate Figures 2, 3, and 4
python scripts/plot_figures.py
```

---

## Workflow Deployment (n8n)

1. Open your n8n instance and select **Import from File**, then upload `Full workflow.json`.
2. Connect your credentials:
   - Google Sheets OAuth2 (for paper title/abstract input and result logging)
   - Groq Cloud / OpenAI API keys (in the Chat Model node)
   - SMTP credentials (for email-based human review approval triggers with **Include** / **Exclude** action buttons)
3. Set the desired confidence threshold in the IF condition node (e.g., `0.90`) and execute.

---

## Citation

```bibtex
@article{masum2026xawlitreview,
  title={An explainable agentic workflow for confidence gated human in the loop scientific literature screening},
  author={Masum, Mohammed Mehedi and Chowdhury, Mahfuzulhoq},
  journal={Discover Applied Sciences},
  year={2026},
  publisher={Springer Nature}
}
```
