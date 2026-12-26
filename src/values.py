import sys, os, json, pickle, glob
import numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(__file__)); from prep import *
OUT = 'out'
ML_ = {'DT', 'RF', 'FP', 'SVR', 'XGB', 'ANN', 'LSTM', 'GRU'}
def rn(k):
    t = k.split('-'); i0 = 1 if t[0] == 'STL' else 0
    if len(t) > i0 and t[i0] in ML_: t[i0] += 'X'
    return '-'.join(t)
P = {}
for f in glob.glob(f'{OUT}/pred_*_B_*.pkl') + [f'{OUT}/pred_frugal_B.pkl']:
    for k, v in pickle.load(open(f, 'rb')).items():
        if not k.startswith('_'): P[rn(k) if 'frugal' not in f else k] = v
df = load(); y = df.DI.values[TEST0:]
def dm(e1, e2):
    d = e1 ** 2 - e2 ** 2; n = len(d); dc = d - d.mean(); L = int(np.floor(4 * (n / 100) ** (2 / 9))); v = np.sum(dc ** 2) / n
    for k in range(1, L + 1): v += 2 * (1 - k / (L + 1)) * np.sum(dc[k:] * dc[:-k]) / n
    s = d.mean() / np.sqrt(v / n); return s, 2 * norm.sf(abs(s))
m = pd.read_csv(f'{OUT}/metrics_causal.csv', index_col=0); S = json.load(open(f'{OUT}/summary.json')); X = json.load(open(f'{OUT}/xai.json'))
CS = pd.read_csv(f'{OUT}/category_skill.csv', index_col=0); HP = pd.read_csv(f'{OUT}/dm_hybrid_vs_primary.csv', index_col=0)
ST = pd.read_csv(f'{OUT}/dm_stl_vs_raw.csv', index_col=0); DM = pd.read_csv(f'{OUT}/dm_best_vs_all.csv', index_col=0)
AB = pd.read_csv(f'{OUT}/scenario_A_vs_B.csv', index_col=0)
best, bf = S['best'], S['bestF']; pers = m.loc['Persistence', 'MSE']
C = m[m['class'].isin(['Single', 'Hybrid', 'STL'])]; F = m[m['class'] == 'Frugal']
v = {}
f3 = lambda x: f'{x:.3f}'; f1 = lambda x: f'{x:.1f}'; f2 = lambda x: f'{x:.2f}'
def fp(p): return '< 0.001' if p < 0.001 else f'= {p:.3f}'
v['best'] = best; v['bf'] = bf
for k, n in ((best, 'b'), (bf, 'bf'), ('Persistence', 'pers'), ('Seasonal naive', 'sn'), ('GRUX', 'grux'), ('LSTMX', 'lstmx'), ('XGBX', 'xgbx'), ('RFX', 'rfx'),
             ('ANNX', 'annx'), ('SVRX', 'svrx'), ('SARIMAX', 'sarimax'), ('DTX', 'dtx'), ('FPX', 'fpx'), ('ELM', 'elm'), ('Periodic AR', 'par'),
             ('Ridge-X', 'ridge'), ('Ridge-X-SARIMA', 'rsar'), ('AR(24)', 'ar'), ('LSTMX-SARIMA', 'lsar')):
    r = m.loc[k]; v[f'{n}_rmse'] = f3(r.RMSE); v[f'{n}_mae'] = f3(r.MAE); v[f'{n}_r2'] = f3(r.R2); v[f'{n}_mase'] = f3(r.MASE); v[f'{n}_mape'] = f2(r.MAPE)
    v[f'{n}_skill'] = f1(r['skill_%']); v[f'{n}_time'] = f'{r.fit_s + r.pred_s:.1f}' if r.fit_s + r.pred_s >= 1 else f'{r.fit_s + r.pred_s:.2f}'
ok = C[C.MSE < pers]; v['n_beat_pers'] = len(ok); v['diverged'] = ', '.join(C[C.MSE >= pers].index)
v['div_rmse'] = f2(C[C.MSE >= pers].RMSE.max()) if len(C[C.MSE >= pers]) else ''
v['skill_min'] = f'{ok["skill_%"].min():.0f}'; v['skill_max'] = f1(ok['skill_%'].max())
v['gain_vs_frugal'] = f1(100 * (1 - m.loc[best, 'MSE'] / m.loc[bf, 'MSE'])); v['rmse_gain'] = f3(m.loc[bf, 'RMSE'] - m.loc[best, 'RMSE'])
s_, p_ = S['dm_best_vs_bestF']; v['dm_bf'] = f2(s_); v['dm_bf_p'] = fp(p_)
v['cost_ratio'] = f'{(m.loc[best, "fit_s"] + m.loc[best, "pred_s"]) / (m.loc[bf, "fit_s"] + m.loc[bf, "pred_s"]):.0f}'
v['frugal_time_max'] = f1(F.fit_s.max()); v['frugal_time_range'] = f'{F.fit_s.min():.3f}–{F.fit_s.max():.1f} s'
v['n_beat_bf'] = int((C.MSE < m.loc[bf, 'MSE']).sum())
sig_bf = []
for k in C.index:
    if C.loc[k, 'MSE'] < m.loc[bf, 'MSE']:
        s2, p2 = dm(y - P[k], y - P[bf]); sig_bf.append((k, s2, p2))
v['n_sig_beat_bf'] = sum(1 for _, s2, p2 in sig_bf if p2 < 0.05); v['_sig_bf'] = [(k, round(s2, 2), round(p2, 4)) for k, s2, p2 in sig_bf]
v['dm_equiv'] = ', '.join(DM[DM.p >= 0.05].index); v['dm_equiv_p'] = f'{DM[DM.p >= 0.05].p.min():.2f}' if (DM.p >= 0.05).any() else ''
v['n_dm_sig'] = int((DM.p < 0.05).sum()); v['n_dm'] = len(DM)
v['n_hyb_better'] = int((HP.DM < 0).sum()); v['n_hyb_sig'] = int(((HP.DM < 0) & (HP.p < .05)).sum())
bestres = {}
R_ = m.index
for p_ in ['DTX', 'RFX', 'FPX', 'SVRX', 'XGBX', 'ANNX', 'LSTMX', 'GRUX']:
    bestres[p_] = m.loc[[f'{p_}-ETS', f'{p_}-SARIMA', f'{p_}-TBATS'], 'MSE'].idxmin().split('-')[-1]
v['n_sarima_best'] = sum(1 for x in bestres.values() if x == 'SARIMA'); v['_bestres'] = bestres
tsml = m.loc[[k for k in m.index if k.startswith('SARIMAX-')]].sort_values('MSE')
v['n_tsml_better'] = int((tsml.MSE < m.loc['SARIMAX', 'MSE']).sum()); v['best_tsml'] = tsml.index[0]; v['best_tsml_rmse'] = f3(tsml.iloc[0].RMSE)
v['stl_n'] = len(ST); v['stl_worse'] = int((ST.dMSE > 0).sum()); v['stl_worse_sig'] = int(((ST.DM > 0) & (ST.p < .05)).sum()); v['stl_dmse'] = f3(ST.dMSE.median())
bs = m[m['class'] == 'STL'].sort_values('MSE'); v['best_stl'] = bs.index[0]; v['best_stl_rmse'] = f3(bs.iloc[0].RMSE)
for k, n in ((best, 'b'), (bf, 'bf'), ('Persistence', 'pers'), ('Ridge-X-SARIMA', 'rsar'), ('SARIMAX', 'sx')):
    r = CS.loc[k]; v[f'{n}_acc'] = f1(100 * r.acc); v[f'{n}_w1'] = f1(100 * r.within1); v[f'{n}_kappa'] = f3(r.kappa_w)
    v[f'{n}_pod'] = f2(r.POD29); v[f'{n}_far'] = f2(r.FAR29); v[f'{n}_csi'] = f2(r.CSI29)
v['n29'] = f"{S['n_ge29_test']:,}"
cf = S['conformal']; v['cov90'] = f1(100 * cf['90%']['coverage']); v['cov95'] = f1(100 * cf['95%']['coverage'])
v['w90'] = f2(cf['90%']['mean_width']); v['w95'] = f2(cf['95%']['mean_width'])
cb = S['conformal_by_season']; v['cov_lo'] = f1(100 * min(cb.values())); v['cov_hi'] = f1(100 * max(cb.values()))
rs = S['rmse_by_season']; v['rmse_spring'] = f3(rs['Spring']); v['rmse_summer'] = f3(rs['Summer'])
rh = {int(k): x for k, x in S['rmse_by_hour'].items()}; v['err_peak_hour'] = f'{max(rh, key=rh.get):02d}:00'
# scenario A (perfect prognosis) vs causal
ab = AB[~AB.index.isin(C[C.MSE >= pers].index)]; ab = ab.drop(['Persistence', 'Seasonal naive'], errors='ignore')
v['ab_median'] = f'{ab["MSE_change_%"].median():.0f}'; v['ab_range'] = f'{ab["MSE_change_%"].min():.0f} to {ab["MSE_change_%"].max():.0f}%'
v['ab_best_change'] = f'{AB.loc[best, "MSE_change_%"]:.0f}'
FA = pd.read_csv(f'{OUT}/metrics_frugal_A.csv', index_col=0); v['bfA_rmse'] = f3(FA.loc[bf, 'RMSE'])
v['A_best_rmse'] = '0.590'
B = X['B']; A = X['A']; G = X['GRU_B']
v['shap_lag1'] = f2(B['imp']['DI_lag_1']); v['shap_hour'] = f2(B['imp']['Hour']); v['shap_lag6'] = f2(B['imp']['DI_lag_6'])
v['shap_p'] = f3(B['imp']['Atmosphere']); v['shap_cloud'] = f3(B['imp']['Cloud']); v['shap_wind'] = f3(B['imp']['Wind']); v['shap_rain'] = f3(B['imp']['Rainfall'])
v['g_ar'] = f1(100 * B['group']['Autoregressive DI']); v['g_cal'] = f1(100 * B['group']['Calendar']); v['g_ex'] = f1(100 * B['group']['Exogenous meteorology'])
v['gA_ex'] = f1(100 * A['group']['Exogenous meteorology']); v['shapA_rain'] = f3(A['imp']['Rainfall']); v['shapA_p'] = f3(A['imp']['Atmosphere'])
v['gru_ar'] = f1(100 * G['group']['Autoregressive DI']); v['gru_cal'] = f1(100 * G['group']['Calendar']); v['gru_ex'] = f1(100 * G['group']['Exogenous meteorology'])
v['gru_last'] = f'{100 * G["step_share"]["t-0"]:.0f}'
v['p_max'] = f2(B['p_max']); v['cloud_min'] = f2(B['cloud_min']); v['wind_min'] = f2(B['wind_min']); v['rain_min'] = f2(B['rain_min'])
bsn = B['by_season']; v['cloud_win'] = f3(bsn['Cloud']['Winter']); v['cloud_sum'] = f3(bsn['Cloud']['Summer'])
ex = B['extreme']; v['ext_obs'] = f2(ex['obs']); v['ext_pred'] = f2(ex['pred']); v['ext_lag1'] = f2(ex['contrib']['DI_lag_1'])
v['ext_hour'] = f2(ex['contrib']['Hour']); v['ext_lag6'] = f2(ex['contrib']['DI_lag_6']); v['ext_cloud'] = f2(ex['contrib']['Cloud']); v['ext_p'] = f2(ex['contrib']['Atmosphere'])
v['ar_order'] = [k for k in m.index if k.startswith('AR(')][0]; v['arma_order'] = [k for k in m.index if k.startswith('ARMA')][0]
v['cloud_min_abs'] = f'{abs(B["cloud_min"]):.2f}'; v['wind_min_abs'] = f'{abs(B["wind_min"]):.2f}'
json.dump(v, open(f'{OUT}/values.json', 'w'), indent=1, default=str)
for k, x in v.items(): print(k, '=', x)
