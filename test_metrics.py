import numpy as np
from src.utils import create_sequences, compute_metrics

def test_create_sequences_and_metrics_small():
    # create a tiny synthetic dataset using the generator to ensure shape correctness
    from src.generate_data import generate_multivariate_ts
    df = generate_multivariate_ts(n_steps=100, seed=42)
    df2 = df.set_index('timestamp')
    feature_cols = [c for c in df2.columns if c not in ('y',)]

    # create sequences with seq_len small
    X_seq, y_seq, scaler_X, scaler_y = create_sequences(df2, feature_cols, 'y', seq_len=10)
    assert X_seq.shape[0] > 0
    assert X_seq.shape[1] == 10
    assert y_seq.shape[0] == X_seq.shape[0]

    # create a simple trivial prediction equal to true values (after inverse transform) and check metrics
    y_true_inv = scaler_y.inverse_transform(y_seq.reshape(-1,1))
    y_pred_inv = y_true_inv.copy()
    metrics = compute_metrics(y_true_inv, y_pred_inv)
    # perfect prediction -> near-zero metrics (floating rounding accepted)
    assert metrics['rmse'] < 1e-6
    assert metrics['mae'] < 1e-6
    assert metrics['mape'] < 1e-3
