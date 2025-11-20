"""Demo training script (run locally where tensorflow is available).
This script expects the CSV at data/synthetic_multivariate_timeseries.csv or it will call the generator.
"""
import os
from pathlib import Path
import json
import numpy as np
import pandas as pd

from src.utils import create_sequences, compute_metrics
from src.model import build_lstm_model

DATA_PATH = Path(__file__).resolve().parent.parent / 'data' / 'synthetic_multivariate_timeseries.csv'

def ensure_data():
    if not DATA_PATH.exists():
        from src.generate_data import generate_multivariate_ts
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df = generate_multivariate_ts(1500)
        df.to_csv(DATA_PATH, index=False)
        print('Generated data at', DATA_PATH)

def main():
    ensure_data()
    df = pd.read_csv(DATA_PATH, parse_dates=['timestamp']).set_index('timestamp')
    target_col = 'y'
    feature_cols = [c for c in df.columns if c != target_col]

    grid = [
        {'seq_len': 30, 'units': 16, 'lr': 1e-3, 'batch_size': 32, 'epochs': 5},
        {'seq_len': 60, 'units': 32, 'lr': 5e-4, 'batch_size': 32, 'epochs': 4},
    ]

    results = []
    best = None

    # Attempt to import tensorflow; if not available, exit gracefully with guidance
    try:
        import tensorflow as tf
    except Exception:
        print('\nTensorFlow is not installed or failed to import. To run training, install the optional dependency:')
        print('  pip install tensorflow')
        return

    for params in grid:
        seq_len = params['seq_len']
        X_seq, y_seq, scaler_X, scaler_y = create_sequences(df, feature_cols, target_col, seq_len=seq_len)
        n = len(X_seq)
        train_end = int(0.7 * n)
        val_end = int(0.85 * n)

        X_train, y_train = X_seq[:train_end], y_seq[:train_end]
        X_val, y_val = X_seq[train_end:val_end], y_seq[train_end:val_end]
        X_test, y_test = X_seq[val_end:], y_seq[val_end:]

        model = build_lstm_model(input_shape=X_train.shape[1:], units=params['units'], lr=params['lr'])
        model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=params['epochs'], batch_size=params['batch_size'], verbose=2)

        preds_scaled = model.predict(X_test)

        # Inverse-transform both true and predicted values to original units before computing metrics
        try:
            y_test_inv = scaler_y.inverse_transform(y_test.reshape(-1, 1)).reshape(-1, 1)
            preds_inv = scaler_y.inverse_transform(preds_scaled).reshape(-1, 1)
        except Exception:
            # If scalers are not available or shapes unexpected, fallback to scaled metrics but warn
            print('Warning: failed to inverse-transform scalers; computing metrics on scaled values')
            y_test_inv = y_test
            preds_inv = preds_scaled

        metrics = compute_metrics(y_test_inv, preds_inv)
        metrics.update(params)
        results.append(metrics)

        if best is None or metrics['rmse'] < best['rmse']:
            best = metrics.copy()

    out_file = Path(__file__).resolve().parent.parent / 'results.json'
    with open(out_file, 'w') as f:
        json.dump(results, f, indent=2)
    print('Saved results to', out_file)
    print('Best config:', best)

if __name__ == '__main__':
    main()
