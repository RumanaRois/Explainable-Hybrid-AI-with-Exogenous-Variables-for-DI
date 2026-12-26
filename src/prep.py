import os
import numpy as np, pandas as pd
DATA = os.environ.get('DI_DATA', 'DI_data.xlsx')
EXOG = ['Rainfall', 'Cloud', 'Atmosphere', 'Wind']
SEAS = ['Season_Spring', 'Season_Summer', 'Season_Winter']
CAL = ['Hour', 'Day', 'Month']
LAGS = [1, 3, 6]
N_TOTAL = 34576; TEST0 = int(N_TOTAL * 0.8); CAL0 = int(TEST0 * 0.8)
_DF = None
def load():
    global _DF
    if _DF is None:
        df = pd.read_excel(DATA); df['DateTime'] = pd.to_datetime(df['DateTime'])
        df = df.set_index('DateTime').asfreq('3h')
        d = pd.get_dummies(df['Season'], prefix='Season').astype(float)
        for c in SEAS: df[c] = d[c]
        df['Hour'] = df.index.hour; df['Day'] = df.index.day; df['Month'] = df.index.month
        _DF = df
    return _DF.copy()
def design(df, target='DI', scenario='A'):
    """Scenario A: exogenous variables valid at the target time t (perfect prognosis).
    Scenario B: exogenous variables lagged by one step (observed at issue time t-1): strictly causal."""
    X = pd.DataFrame(index=df.index)
    ex = df[EXOG] if scenario == 'A' else df[EXOG].shift(1)
    for c in EXOG: X[c] = ex[c]
    for c in CAL: X[c] = df[c]
    for l in LAGS: X[f'DI_lag_{l}'] = df[target].shift(l)
    for c in SEAS: X[c] = df[c]
    return X, df[target]
def mase_den(ytr): return np.mean(np.abs(np.diff(np.asarray(ytr))))
def metrics(y, p, den):
    y = np.asarray(y); p = np.asarray(p); e = y - p
    return dict(MSE=np.mean(e ** 2), RMSE=np.sqrt(np.mean(e ** 2)), MAE=np.mean(np.abs(e)),
                MAPE=100 * np.mean(np.abs(e / y)), MASE=np.mean(np.abs(e)) / den,
                R2=1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))
