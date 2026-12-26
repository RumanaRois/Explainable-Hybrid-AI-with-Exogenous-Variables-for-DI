"""Frugal / lightweight benchmarks (FrugalCast-equivalent families) under the same split and one-step causal protocol.
usage: python frugal.py <A|B>   -> out/pred_frugal_<scen>.pkl (predictions + timings)"""
import sys, os, time, pickle, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
from prep import *
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from bench import resid_onestep, hw_filter
import lightgbm as lgb
OUT = 'out'; SEED = 42
SCEN = sys.argv[1] if len(sys.argv) > 1 else 'B'
df = load(); y = df['DI'].values; n = len(y); idx = df.index
first = 8; hr = idx.hour.values; mo = idx.month.values
TE = slice(TEST0, None); FIT = slice(first, TEST0); FITA = slice(first, CAL0); CALB = slice(CAL0, TEST0)
P, T = {}, {}
def put(name, pred, fit_s, pred_s):
    P[name] = np.asarray(pred, float)[-(n - TEST0):] if len(pred) != n - TEST0 else np.asarray(pred, float)
    T[name] = (fit_s, pred_s); print(f'{name:28s} fit {fit_s:8.2f}s', flush=True)
def bic_ar_order(series, pmax):
    """OLS AR(p) on a series; choose p by BIC."""
    best = None
    for p in range(1, pmax + 1):
        Z = np.column_stack([series[p - k - 1:len(series) - k - 1] for k in range(p)]); t = series[p:]
        Z1 = np.column_stack([np.ones(len(t)), Z]); beta, *_ = np.linalg.lstsq(Z1, t, rcond=None)
        rss = np.sum((t - Z1 @ beta) ** 2); m = len(t); bic = m * np.log(rss / m) + (p + 1) * np.log(m)
        if best is None or bic < best[0]: best = (bic, p, beta)
    return best[1], best[2]
def ar_onestep(series_full, p, beta):
    Z = np.column_stack([np.r_[np.full(k + 1, np.nan), series_full[:-k - 1]] for k in range(p)])
    return beta[0] + Z @ beta[1:]

if SCEN == 'B':
    # ----------------------------------------------------------------- univariate references (inherently causal)
    clim = pd.Series(y[:TEST0]).groupby([mo[:TEST0], hr[:TEST0]]).mean()
    C = clim.loc[list(zip(mo, hr))].values                                   # climatology for every time step (dev only)
    put('Climatology', C[TEST0:], 0.0, 0.0)
    t0 = time.time(); ylag = np.r_[np.nan, y[:-1]]; Clag = np.r_[np.nan, C[:-1]]
    put('Smart persistence', (C + (ylag - Clag))[TEST0:], time.time() - t0, 0.0)  # climatology + persisted anomaly
    t0 = time.time()
    Z = np.column_stack([np.ones(TEST0 - first), ylag[FIT], C[FIT]]); beta, *_ = np.linalg.lstsq(Z, y[FIT], rcond=None)
    ft = time.time() - t0
    put('CLIPER', beta[0] + beta[1] * ylag[TEST0:] + beta[2] * C[TEST0:], ft, 0.0)
    # SES and Holt-Winters as one-step filters with parameters estimated on the development period
    t0 = time.time(); ses = ExponentialSmoothing(y[:TEST0], initialization_method='estimated').fit(); ft = time.time() - t0
    a = ses.params['smoothing_level']; l = ses.params['initial_level']; out = np.empty(n)
    for t in range(n): out[t] = l; l = a * y[t] + (1 - a) * l
    put('SES', out[TEST0:], ft, 0.0)
    t0 = time.time()
    hw = ExponentialSmoothing(y[TEST0 - 8760:TEST0], trend='add', damped_trend=True, seasonal='add', seasonal_periods=8,
                              initialization_method='estimated').fit(); ft = time.time() - t0
    put('Holt-Winters', hw_filter(hw.params, y[TEST0 - 8760:])[8760:], ft, 0.0)
    # Theta: additive diurnal de-seasonalisation, SES with half the linear drift
    t0 = time.time(); hp = pd.Series(y[:TEST0]).groupby(hr[:TEST0]).mean(); S = hp.loc[hr].values; d = y - S
    sesd = ExponentialSmoothing(d[:TEST0], initialization_method='estimated').fit(); a = sesd.params['smoothing_level']
    b0 = np.polyfit(np.arange(TEST0), d[:TEST0], 1)[0]; l = sesd.params['initial_level']; out = np.empty(n)
    for t in range(n): out[t] = l + 0.5 * b0 / a; l = a * d[t] + (1 - a) * l
    put('Theta', (out + S)[TEST0:], time.time() - t0, 0.0)
    # AR(p) by BIC (p <= 24, i.e. 3 days)
    t0 = time.time(); p, beta = bic_ar_order(y[:TEST0], 24); ft = time.time() - t0
    put(f'AR({p})', ar_onestep(y, p, beta)[TEST0:], ft, 0.0)
    # ARMA(p,q) selected by BIC on the last 3 years of the development period
    t0 = time.time(); best = None
    for o in [(1, 0, 1), (2, 0, 1), (2, 0, 2), (3, 0, 1)]:
        f = SARIMAX(y[TEST0 - 8760:TEST0], order=o, trend='c').fit(disp=False, maxiter=100)
        if best is None or f.bic < best[0]: best = (f.bic, o, f)
    ft = time.time() - t0; t1 = time.time(); pr = best[2].apply(y[TEST0 - 8760:], trend='c').predict()[8760:]
    put(f'ARMA{best[1][0], best[1][2]}'.replace(' ', ''), pr, ft, time.time() - t1)
    # Periodic AR: one AR(p) per observation hour, p <= 16 by BIC
    t0 = time.time(); par = np.full(n, np.nan)
    for h in range(0, 24, 3):
        best = None
        for p in range(1, 17):
            rows = np.where((hr == h) & (np.arange(n) >= p) & (np.arange(n) < TEST0))[0]
            Z = np.column_stack([np.ones(len(rows))] + [y[rows - k - 1] for k in range(p)]); bta, *_ = np.linalg.lstsq(Z, y[rows], rcond=None)
            rss = np.sum((y[rows] - Z @ bta) ** 2); m = len(rows); bic = m * np.log(rss / m) + (p + 1) * np.log(m)
            if best is None or bic < best[0]: best = (bic, p, bta)
        _, p, bta = best; rows = np.where((hr == h) & (np.arange(n) >= TEST0))[0]
        par[rows] = bta[0] + np.column_stack([y[rows - k - 1] for k in range(p)]) @ bta[1:]
    put('Periodic AR', par[TEST0:], time.time() - t0, 0.0)
    # kNN analogues on the last 8 observations (one day), k chosen on the calibration block
    W = np.column_stack([np.r_[np.full(k + 1, np.nan), y[:-k - 1]] for k in range(8)])
    t0 = time.time(); bestk = None
    for k in (5, 10, 20, 40):
        m = KNeighborsRegressor(k, weights='distance').fit(W[FITA], y[FITA]); e = np.mean((y[CALB] - m.predict(W[CALB])) ** 2)
        if bestk is None or e < bestk[0]: bestk = (e, k)
    m = KNeighborsRegressor(bestk[1], weights='distance').fit(W[FIT], y[FIT]); ft = time.time() - t0
    t1 = time.time(); put('kNN analogues', m.predict(W[TE]), ft, time.time() - t1)
    # Univariate ELM: 8 lags + hour (sin/cos); 200 tanh units, ridge readout
    Hc = np.column_stack([np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)])
    U = np.column_stack([W, Hc])
    def elm(Xa, ya, Xb, nh=200, lam=1e-2, seed=SEED):
        sc = StandardScaler().fit(Xa); rng = np.random.default_rng(seed)
        Wi = rng.normal(size=(Xa.shape[1], nh)) / np.sqrt(Xa.shape[1]); bi = rng.normal(size=nh)
        Ha = np.tanh(sc.transform(Xa) @ Wi + bi); beta = np.linalg.solve(Ha.T @ Ha + lam * np.eye(nh), Ha.T @ ya)
        return np.tanh(sc.transform(Xb) @ Wi + bi) @ beta
    t0 = time.time(); pr = elm(U[FIT], y[FIT], U[TE]); put('ELM', pr, time.time() - t0, 0.0)

# --------------------------------------------------------------------- lightweight learners with exogenous inputs (X)
X, _ = design(df, 'DI', SCEN)
Hd = pd.get_dummies(pd.Series(hr, index=idx), prefix='h').astype(float)
F = pd.concat([X[EXOG + [f'DI_lag_{l}' for l in LAGS] + SEAS], Hd,
               pd.DataFrame({'m_sin': np.sin(2 * np.pi * mo / 12), 'm_cos': np.cos(2 * np.pi * mo / 12)}, index=idx)], axis=1)
Fv = F.values
def fitpred(make, Xa, ya, Xb, scale=True):
    sc = StandardScaler().fit(Xa) if scale else None
    tr = (lambda Z: sc.transform(Z)) if scale else (lambda Z: Z)
    t0 = time.time(); m = make().fit(tr(Xa), ya); ft = time.time() - t0
    t1 = time.time(); p = m.predict(tr(Xb)); return p, ft, time.time() - t1
def pick_alpha(make_a, grid):
    best = None
    for a in grid:
        p, *_ = fitpred(lambda: make_a(a), Fv[FITA], y[FITA], Fv[CALB]); e = np.mean((y[CALB] - p) ** 2)
        if best is None or e < best[0]: best = (e, a)
    return best[1]
lin = {'OLS-X': lambda: LinearRegression(),
       'Ridge-X': (lambda a=pick_alpha(lambda a: Ridge(alpha=a), [0.01, 0.1, 1, 10, 100]): Ridge(alpha=a)),
       'Lasso-X': (lambda a=pick_alpha(lambda a: Lasso(alpha=a, max_iter=5000), [1e-4, 1e-3, 1e-2, 1e-1]): Lasso(alpha=a, max_iter=5000))}
for nm, mk in lin.items():
    p, ft, pt = fitpred(mk, Fv[FIT], y[FIT], Fv[TE]); put(nm, p, ft, pt)
    if nm == 'Ridge-X':                          # frugal hybrid: Ridge-X + SARIMA residual correction (same protocol as ML-TS)
        pc, fc, _ = fitpred(mk, Fv[FITA], y[FITA], Fv[CALB]); t0 = time.time()
        e = resid_onestep('SARIMA', y[CALB] - pc, y[TE] - p); put('Ridge-X-SARIMA', p + e, ft + fc + time.time() - t0, pt)
# ELM with exogenous inputs
def elmX(Xa, ya, Xb, nh=300, lam=1e-1, seed=SEED):
    sc = StandardScaler().fit(Xa); rng = np.random.default_rng(seed)
    Wi = rng.normal(size=(Xa.shape[1], nh)) / np.sqrt(Xa.shape[1]); bi = rng.normal(size=nh)
    Ha = np.tanh(sc.transform(Xa) @ Wi + bi); beta = np.linalg.solve(Ha.T @ Ha + lam * np.eye(nh), Ha.T @ ya)
    return np.tanh(sc.transform(Xb) @ Wi + bi) @ beta
t0 = time.time(); put('ELM-X', elmX(Fv[FIT], y[FIT], Fv[TE]), time.time() - t0, 0.0)
# LightGBM (lightweight gradient boosting, default-sized model)
mk = lambda: lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=SEED, n_jobs=1, verbose=-1)
p, ft, pt = fitpred(mk, X.values[FIT], y[FIT], X.values[TE], scale=False); put('LightGBM-X', p, ft, pt)
P['_y'] = y[TEST0:]; P['_idx'] = idx[TEST0:]; P['_time'] = T
pickle.dump(P, open(f'{OUT}/pred_frugal_{SCEN}.pkl', 'wb'))
den = mase_den(y[:TEST0])
print(pd.DataFrame({k: metrics(y[TEST0:], v, den) for k, v in P.items() if not k.startswith('_')}).T.sort_values('MSE').round(4).to_string())
