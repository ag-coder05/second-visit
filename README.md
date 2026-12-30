# Second Visit

A customer retention analysis using the UCI Online Retail II dataset.

The project explores how an online retailer can allocate a limited
retention budget by combining customer purchase history, churn
probabilities and expected financial returns.

## Approach

- Clean and reconcile transaction data
- Build customer features using historical transactions
- Evaluate churn predictions on future time windows
- Compare three retention targeting strategies
- Explore campaign decisions through an interactive Streamlit app

## Run locally

Requires Python 3.12.

```bash
uv venv .venv --python 3.12
uv pip install -r requirements.txt
```

Activate the virtual environment, then run:

```bash
python -m streamlit run app/main.py
```

## Project structure

- `src/` — Data processing and modelling
- `app/` — Interactive application
- `tests/` — Validation and leakage checks
- `results/` — Precomputed application data
- `reports/` — Analysis and evaluation outputs