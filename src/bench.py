"""82 one-step-ahead (3 h) DI forecasting configurations; usage: python bench.py <raw|stl> <A|B> <group> [notbats]
Saves out/pred_<track>_<scen>_<group>.pkl with test predictions and wall-clock timings (s)."""
import sys, os, time, pickle, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
from prep import *
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
OUT = 'out'; os.makedirs(OUT, exist_ok=True)
SEED = 42
np.random.seed(SEED)

def build(track, scenario):
    df = load(); z = df['DI'].copy(); s = pd.Series(0.0, index=df.index)
    if track == 'stl':
        st = STL(z.iloc[:TEST0], period=8, robust=True).fit()
        s.iloc[:TEST0] = st.seasonal.values
        last = st.seasonal.iloc[-8 * 30:]
        prof = last.groupby(last.index.hour).mean()
        s.iloc[TEST0:] = prof.loc[df.index[TEST0:].hour].values
        df['DI_sa'] = z - s
        X, zt = design(df, 'DI_sa', scenario)
    else:
        X, zt = design(df, 'DI', scenario)
    return df, X, zt, s

def nn_fit_predict(kind, Xtr, ytr, Xte, win=6, seed=SEED):
    import torch, torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(1)
    sx = StandardScaler().fit(Xtr); sy = StandardScaler().fit(ytr.reshape(-1, 1))
    A = sx.transform(Xtr).astype(np.float32); b = sy.transform(ytr.reshape(-1, 1)).astype(np.float32).ravel()
    B = sx.transform(Xte).astype(np.float32)
    if kind == 'ann':
        Atr, btr, Ate = A, b, B
        net = nn.Sequential(nn.Linear(A.shape[1], 256), nn.ReLU(), nn.Dropout(0.1),
                            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1),
                            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        fwd = lambda x: net(x).squeeze(-1)
    else:
        def seq(M, head=None):
            M2 = M if head is None else np.vstack([head, M])
            idx = np.arange(win - 1, len(M2))
            return np.stack([M2[i - win + 1:i + 1] for i in idx])
        Atr = seq(A); btr = b[win - 1:]
        Ate = seq(B, A[-(win - 1):])            # test windows use the last training rows as history
        Rnn = nn.LSTM if kind == 'lstm' else nn.GRU
        class Net(nn.Module):
            def __init__(s):
                super().__init__(); s.r = Rnn(A.shape[1], 50, num_layers=2, batch_first=True, dropout=0.1); s.o = nn.Linear(50, 1)
            def forward(s, x):
                h, _ = s.r(x); return s.o(h[:, -1]).squeeze(-1)
        net = Net(); fwd = net
    nv = int(0.1 * len(Atr)); Xt_, yt_ = torch.tensor(Atr[:-nv]), torch.tensor(btr[:-nv])
    Xv_, yv_ = torch.tensor(Atr[-nv:]), torch.tensor(btr[-nv:])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3); lossf = nn.MSELoss()
    best, bad, state = 1e9, 0, None
    for ep in range(60):
        net.train(); perm = torch.randperm(len(Xt_))
        for i in range(0, len(perm), 256):
            j = perm[i:i + 256]; opt.zero_grad(); l = lossf(fwd(Xt_[j]), yt_[j]); l.backward(); opt.step()
        net.eval()
        with torch.no_grad(): vl = lossf(fwd(Xv_), yv_).item()
        if vl < best - 1e-5: best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 8: break
    net.load_state_dict(state); net.eval()
    t0 = time.time()
    with torch.no_grad(): p = fwd(torch.tensor(Ate)).numpy()
    NN_INFER[0] = time.time() - t0
    return sy.inverse_transform(p.reshape(-1, 1)).ravel()
NN_INFER = [0.0]

def prophet_fit_predict(Xtr, ytr, Xte, idx_tr, idx_te):
    from prophet import Prophet
    import logging; logging.getLogger('cmdstanpy').setLevel(logging.ERROR)
    tr = Xtr.copy(); tr['ds'] = idx_tr; tr['y'] = ytr
    te = Xte.copy(); te['ds'] = idx_te
    m = Prophet(daily_seasonality=True, weekly_seasonality=False, yearly_seasonality=True)
    for c in Xtr.columns: m.add_regressor(c)
    m.fit(tr)
    return m.predict(te)['yhat'].values

TUNED = {}
def tuned_params(name, Xa, ya, Xb, yb):
    if name in TUNED: return TUNED[name]
    if name == 'DT':
        grid = [dict(max_depth=d, min_samples_leaf=l) for d in (6, 8, 10, 12) for l in (20, 50)]
        mk = lambda g: DecisionTreeRegressor(random_state=SEED, **g)
    elif name == 'RF':
        grid = [dict(max_depth=d, min_samples_leaf=l) for d in (12, 20) for l in (5, 20)]
        mk = lambda g: RandomForestRegressor(n_estimators=200, max_features=0.5, n_jobs=1, random_state=SEED, **g)
    elif name == 'XGB':
        grid = [dict(n_estimators=n, max_depth=d) for n in (300, 600) for d in (4, 6)]
        mk = lambda g: XGBRegressor(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=1, **g)
    sc = []
    for g in grid:
        p = mk(g).fit(Xa, ya).predict(Xb); sc.append(np.mean((yb - p) ** 2))
    TUNED[name] = grid[int(np.argmin(sc))]
    print(name, 'tuned', TUNED[name], flush=True)
    return TUNED[name]

def primary(name, Xtr, ytr, Xte, idx_tr=None, idx_te=None, tune_data=None):
    """Returns (test prediction, fitted model or None, fit seconds, predict seconds)."""
    Xtr_, Xte_ = Xtr.values, Xte.values
    if name in ('DT', 'RF', 'XGB'):
        g = tuned_params(name, *tune_data)
        m = {'DT': lambda: DecisionTreeRegressor(random_state=SEED, **g),
             'RF': lambda: RandomForestRegressor(n_estimators=200, max_features=0.5, n_jobs=1, random_state=SEED, **g),
             'XGB': lambda: XGBRegressor(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=1, **g)}[name]()
        t0 = time.time(); m.fit(Xtr_, ytr); t1 = time.time(); p = m.predict(Xte_); t2 = time.time()
        return p, m, t1 - t0, t2 - t1
    if name == 'SVR':
        m = make_pipeline(StandardScaler(), SVR(kernel='rbf', C=100, epsilon=0.1, gamma='scale'))
        t0 = time.time(); m.fit(Xtr_, ytr); t1 = time.time(); p = m.predict(Xte_); t2 = time.time()
        return p, m, t1 - t0, t2 - t1
    if name in ('ANN', 'LSTM', 'GRU'):
        t0 = time.time(); p = nn_fit_predict(name.lower(), Xtr_, ytr, Xte_); t2 = time.time()
        return p, None, t2 - t0 - NN_INFER[0], NN_INFER[0]
    if name == 'FP':
        t0 = time.time(); p = prophet_fit_predict(Xtr, ytr, Xte, idx_tr, idx_te); t2 = time.time()
        return p, None, t2 - t0, 0.0
    raise ValueError(name)

def hw_filter(params, y, m=8):
    a, b_, g, phi = params['smoothing_level'], params['smoothing_trend'], params['smoothing_seasonal'], params['damping_trend']
    l, b = params['initial_level'], params['initial_trend']
    s = list(np.asarray(params['initial_seasons'], float))
    out = np.empty(len(y))
    for t, yt in enumerate(y):
        st = s[-m]; out[t] = l + phi * b + st
        ln = a * (yt - st) + (1 - a) * (l + phi * b)
        bn = b_ * (ln - l) + (1 - b_) * phi * b
        s.append(g * (yt - l - phi * b) + (1 - g) * st)
        l, b = ln, bn
    return out

def resid_onestep(kind, r_cal, r_test):
    full = np.concatenate([r_cal, r_test]); n = len(r_cal)
    if kind == 'ETS':
        f = ExponentialSmoothing(r_cal, trend='add', damped_trend=True, seasonal='add', seasonal_periods=8,
                                 initialization_method='estimated').fit()
        return hw_filter(f.params, full)[n:]
    if kind == 'SARIMA':                      # residual model: no exogenous inputs
        f = SARIMAX(r_cal, order=(1, 0, 1), seasonal_order=(1, 0, 1, 8)).fit(disp=False)
        return f.apply(full).predict()[n:]
    if kind == 'TBATS':
        from tbats import TBATS
        est = TBATS(seasonal_periods=[8], use_box_cox=False, use_trend=False, use_damped_trend=False, n_jobs=1, show_warnings=False)
        mdl = est.fit(r_cal)
        mdl.fit(full)
        return np.asarray(mdl.y_hat)[n:]
    raise ValueError(kind)

SX_EXOG = EXOG + SEAS
def sarimax_onestep(df, z, scenario, n_end, track):
    ex = df[SX_EXOG].astype(float) if scenario == 'A' else df[SX_EXOG].astype(float).assign(**{c: df[c].shift(1) for c in EXOG})
    ex = ex.bfill()
    cache = f'{OUT}/sarimax_{track}_{scenario}.pkl'
    if os.path.exists(cache): return pickle.load(open(cache, 'rb'))
    best = None; t0 = time.time()
    for o, so in [((0, 0, 1), (1, 0, 0, 8)), ((1, 0, 1), (1, 0, 1, 8)), ((2, 0, 1), (1, 0, 1, 8))]:
        w0 = n_end - 8760
        f = SARIMAX(z.iloc[w0:n_end].values, exog=ex.iloc[w0:n_end].values, order=o, seasonal_order=so).fit(disp=False, maxiter=100)
        print('SARIMAX', o, so, 'AIC', round(f.aic, 1), flush=True)
        if best is None or f.aic < best[0]: best = (f.aic, o, so, f)
    t_fit = time.time() - t0
    t1 = time.time(); f = best[3].apply(z.values, exog=ex.values); fitted = f.predict(); t_pred = time.time() - t1
    res = dict(order=best[1], sorder=best[2], aic=best[0], pred=fitted, fit_s=t_fit, pred_s=t_pred)
    pickle.dump(res, open(cache, 'wb'))
    return res

def run(track, scen, group, notbats=False):
    df, X, z, s = build(track, scen)
    first = 8
    I_fit_a = slice(first, CAL0); I_cal = slice(CAL0, TEST0); I_fit = slice(first, TEST0); I_te = slice(TEST0, None)
    y_te = df['DI'].values[TEST0:]; s_te = s.values[TEST0:]
    P = {}; T = {}
    tune_data = (X.values[I_fit_a], z.values[I_fit_a], X.values[I_cal], z.values[I_cal])
    pre = 'STL-' if track == 'stl' else ''
    if group == 'naive':
        P['Persistence'] = df['DI'].shift(1).values[TEST0:]; P['Seasonal naive'] = df['DI'].shift(8).values[TEST0:]
        T['Persistence'] = T['Seasonal naive'] = (0.0, 0.0)
    elif group in ('DT', 'RF', 'XGB', 'SVR', 'ANN', 'LSTM', 'GRU', 'FP'):
        nm = group; TUNED.clear()
        p_cal, _, fc, _ = primary(nm, X.iloc[I_fit_a], z.values[I_fit_a], X.iloc[I_cal], X.index[I_fit_a], X.index[I_cal], tune_data)
        p_te, model, ff, fp_ = primary(nm, X.iloc[I_fit], z.values[I_fit], X.iloc[I_te], X.index[I_fit], X.index[I_te], tune_data)
        r_cal = z.values[I_cal] - p_cal; r_te = z.values[I_te] - p_te
        P[pre + nm] = p_te + s_te; T[pre + nm] = (ff, fp_)
        np.save(f'{OUT}/calres_{track}_{scen}_{nm}.npy', r_cal)
        if nm == 'XGB' and model is not None: pickle.dump(model, open(f'{OUT}/xgb_{track}_{scen}.pkl', 'wb'))
        for k in (('ETS', 'SARIMA') if notbats else ('ETS', 'SARIMA', 'TBATS')):
            t = time.time(); e = resid_onestep(k, r_cal, r_te); dt_ = time.time() - t
            P[f'{pre}{nm}-{k}'] = p_te + e + s_te
            T[f'{pre}{nm}-{k}'] = (ff + fc + dt_, fp_)            # primary (full + calibration fit) + residual model
            print(nm, k, round(dt_), 's', flush=True)
    elif group == 'SARIMAX':
        res = sarimax_onestep(df, z, scen, TEST0, track)
        P[pre + 'SARIMAX'] = res['pred'][TEST0:] + s_te; T[pre + 'SARIMAX'] = (res['fit_s'], res['pred_s'])
    elif group.startswith('SX-'):
        nm = group[3:]
        res = sarimax_onestep(df, z, scen, TEST0, track)
        r = pd.Series(z.values - res['pred'], index=df.index)
        XR = pd.DataFrame({f'res_lag_{l}': r.shift(l) for l in (1, 2, 3, 6, 8)}, index=df.index)   # error term only
        tdR = (XR.values[I_fit_a], r.values[I_fit_a], XR.values[I_cal], r.values[I_cal])
        TUNED.clear()
        I_r = slice(TEST0 - 8760, TEST0) if nm == 'SVR' else I_fit
        e_te, _, ff, fp_ = primary(nm, XR.iloc[I_r], r.values[I_r], XR.iloc[I_te], XR.index[I_r], XR.index[I_te], tdR)
        lab = pre + 'SARIMAX-' + nm
        P[lab] = res['pred'][TEST0:] + e_te + s_te; T[lab] = (res['fit_s'] + ff, res['pred_s'] + fp_)
    P['_y'] = y_te; P['_idx'] = df.index[TEST0:]; P['_time'] = T
    pickle.dump(P, open(f'{OUT}/pred_{track}_{scen}_{group}.pkl', 'wb'))

if __name__ == '__main__':
    t0 = time.time()
    run(sys.argv[1], sys.argv[2], sys.argv[3], notbats=len(sys.argv) > 4 and sys.argv[4] == '1')
    print('done', sys.argv[1:], round(time.time() - t0), 's', flush=True)
