"""Generate a synthetic multivariate time series CSV.
Usage:
    python -m src.generate_data --out data/synthetic.csv --n_steps 1500
"""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

def generate_multivariate_ts(n_steps=1500, seed=123):
    np.random.seed(seed)
    t = np.arange(n_steps)

    trend = 0.0005 * t
    yearly = 2.0 * np.sin(2 * np.pi * t / 365.0)
    weekly = 0.5 * np.sin(2 * np.pi * t / 7.0)
    noise = 0.3 * np.random.randn(n_steps)

    exog1 = 0.8 * np.sin(2 * np.pi * t / 90.0) + 0.2 * np.random.randn(n_steps)
    exog2 = np.where(((t % 365) < 7), 1.0, 0.0) * (np.sin(2*np.pi*t/30.0))
    exog3 = np.random.randn(n_steps) * 0.2

    ar = np.zeros(n_steps)
    for i in range(2, n_steps):
        ar[i] = 0.6 * ar[i-1] - 0.2 * ar[i-2] + 0.05 * noise[i-1]

    y = 10 + 1.5*trend + yearly + 0.8*weekly + 0.9*ar + 0.7*exog1 + 0.3*exog2 + 0.5*exog3 + 0.5*noise

    df = pd.DataFrame({
        "timestamp": pd.date_range("2015-01-01", periods=n_steps, freq="D"),
        "y": y,
        "trend": trend,
        "yearly": yearly,
        "weekly": weekly,
        "ar_component": ar,
        "exog1": exog1,
        "exog2": exog2,
        "exog3": exog3
    })
    return df

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=str, default='data/synthetic_multivariate_timeseries.csv')
    parser.add_argument('--n_steps', type=int, default=1500)
    parser.add_argument('--seed', type=int, default=123)
    args = parser.parse_args()

    df = generate_multivariate_ts(n_steps=args.n_steps, seed=args.seed)
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(outp, index=False)
    print('Wrote', outp)
