# Advanced Time Series Forecasting (LSTM + XAI)

This repository provides an end-to-end example of multivariate time series forecasting using an LSTM model and explainable AI (SHAP) techniques. The data is synthetic and can be generated with the included generator. The project is structured so you can run tests in CI without TensorFlow installed, and run training locally where TensorFlow is available.

## Quick start

1. Create a virtual environment and install dev requirements:

```bash
python -m venv .venv
source .venv/bin/activate    # or `.venv\Scripts\activate` on Windows
pip install -r requirements-dev.txt
```

2. Generate the dataset (this writes `data/synthetic_multivariate_timeseries.csv`):

```bash
python -m src.generate_data --out data/synthetic_multivariate_timeseries.csv --n_steps 1500
```

3. Run the demo training (requires TensorFlow):

```bash
python -m src.train_demo
```

4. Run tests:

```bash
pytest -q
```

## What changed / What this repo contains

- `src/generate_data.py` — synthetic multivariate time series generator.
- `src/utils.py` — sequence creation and metrics (with scalers returned so inversion is possible).
- `src/model.py` — small LSTM builder.
- `src/train_demo.py` — demo training script. **Metrics are now computed in original `y` units** (inverse-transformed) before being saved or compared.
- `tests/test_metrics.py` — new unit tests verifying metrics and shapes.
- `requirements-dev.txt` — pinned dev requirements for CI and local development.

## Notes

- TensorFlow and SHAP are optional for CI; they are required for training and explainability examples. Install them locally when you want to train or produce SHAP plots.
- Large or generated artifacts (e.g. `data/`, `report.docx`) should be kept out of git or placed under `data/` and documented. This project keeps the repo tidy and CI-friendly.

## Contribution & License

See `LICENSE` (MIT). Please open PRs for changes. CI will run tests on push.
