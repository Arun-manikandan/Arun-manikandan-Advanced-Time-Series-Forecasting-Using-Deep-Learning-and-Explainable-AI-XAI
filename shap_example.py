"""Illustrative SHAP usage notes. Requires `shap` and TensorFlow installed locally.

Run this locally after training a model and saving weights.
"""
from src.model import build_lstm_model
from src.utils import create_sequences

try:
    import shap
except Exception:
    print('SHAP is not installed. Install with `pip install shap` to run explainability examples.')
    raise

def run_shap_demo(model, X_background, X_explain):
    # model: trained Keras model, X_background: numpy array background, X_explain: array to explain
    explainer = shap.GradientExplainer(model, X_background)
    shap_values = explainer.shap_values(X_explain)
    shap.summary_plot(shap_values, X_explain)

if __name__ == '__main__':
    print('This module contains a helper `run_shap_demo` used for local explainability runs.')
