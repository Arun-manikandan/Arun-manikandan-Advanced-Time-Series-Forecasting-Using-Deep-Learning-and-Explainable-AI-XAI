"""Helper utilities: sequence creation and metrics."""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

def create_sequences(df, feature_cols, target_col, seq_len=60):
    """Create sliding-window sequences from a DataFrame.

    Returns:
        X_seq (np.ndarray): shape (n_samples, seq_len, n_features)
        y_seq (np.ndarray): shape (n_samples, 1) -- scaled target values
        scaler_X (StandardScaler): fitted scaler for features
        scaler_y (StandardScaler): fitted scaler for target
    """
    X = df[feature_cols].values
    y = df[target_col].values.reshape(-1,1)

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    Xs = scaler_X.fit_transform(X)
    ys = scaler_y.fit_transform(y)

    n = len(df)
    seq_X = []
    seq_y = []
    for i in range(seq_len, n):
        seq_X.append(Xs[i-seq_len:i, :])
        seq_y.append(ys[i, 0])
    return np.array(seq_X), np.array(seq_y).reshape(-1,1), scaler_X, scaler_y

def compute_metrics(y_true, y_pred):
    """Compute RMSE, MAE, MAPE.

    Expects inputs in original units (not scaled). If scaled values are passed, results will reflect scaled-space.
    """
    y_true = y_true.reshape(-1,1)
    y_pred = y_pred.reshape(-1,1)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    denom = np.maximum(np.abs(y_true), 1e-6)
    mape = (np.mean(np.abs((y_true - y_pred) / denom))) * 100.0
    return {'rmse': float(rmse), 'mae': float(mae), 'mape': float(mape)}
