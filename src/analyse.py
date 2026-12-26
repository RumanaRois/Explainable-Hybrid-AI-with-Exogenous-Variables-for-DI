"""Evaluation of the causal (scenario B) benchmark + frugal models; scenario A (perfect prognosis) comparison."""
import sys, os, glob, pickle, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
from scipy.stats import norm
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
sys.path.insert(0, os.path.dirname(__file__)); from prep import *
OUT = 'out'; FIG = 'fig'; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
df = load(); den = mase_den(df['DI'].iloc[:TEST0]); y = df['DI'].values[TEST0:]; idx = df.index[TEST0:]
EDGES = [-np.inf, 21, 24, 27, 29, 32, np.inf]
ML_ = {'DT', 'RF', 'FP', 'SVR', 'XGB', 'ANN', 'LSTM', 'GRU'}
def rn(k):
    t = k.split('-'); i0 = 1 if t[0] == 'STL' else 0
    if len(t) > i0 and t[i0] in ML_: t[i0] += 'X'
    return '-'.join(t)
def collect(track, scen):
    P, T = {}, {}
    for f in sorted(glob.glob(f'{OUT}/pred_{track}_{scen}_*.pkl')):
        d = pickle.load(open(f, 'rb'))
        for k, v in d.items():
            if not k.startswith('_'): P[rn(k)] = v
        for k, v in d.get('_time', {}).items(): T[rn(k)] = v
    return P, T
def dm(e1, e2):
    d = e1 ** 2 - e2 ** 2; n = len(d); dc = d - d.mean(); L = int(np.floor(4 * (n / 100) ** (2 / 9)))
    v = np.sum(dc ** 2) / n
    for k in range(1, L + 1): v += 2 * (1 - k / (L + 1)) * np.sum(dc[k:] * dc[:-k]) / n
    s = d.mean() / np.sqrt(v / n); return s, 2 * norm.sf(abs(s))
R, TR = collect('raw', 'B'); S, TS = collect('stl', 'B')
F = pickle.load(open(f'{OUT}/pred_frugal_B.pkl', 'rb')); TF = F['_time']; F = {k: v for k, v in F.items() if not k.startswith('_')}
FA = pickle.load(open(f'{OUT}/pred_frugal_A.pkl', 'rb')); FA = {k: v for k, v in FA.items() if not k.startswith('_')}
COMPLEX = {**R, **S}; COMPLEX.pop('Persistence', None); COMPLEX.pop('Seasonal naive', None)
assert len(COMPLEX) == 82, (len(COMPLEX), sorted(COMPLEX))
REF = {'Persistence': R['Persistence'], 'Seasonal naive': R['Seasonal naive']}
ALL = {**REF, **F, **COMPLEX}
TIME = {**TR, **TS, **TF}
met = pd.DataFrame({k: metrics(y, v, den) for k, v in ALL.items()}).T
met['fit_s'] = [TIME.get(k, (np.nan, np.nan))[0] for k in met.index]; met['pred_s'] = [TIME.get(k, (np.nan, np.nan))[1] for k in met.index]
met['class'] = ['Reference' if k in REF else ('Frugal' if k in F else ('STL' if k.startswith('STL-') else ('Hybrid' if '-' in k else 'Single'))) for k in met.index]
pers = met.loc['Persistence', 'MSE']; met['skill_%'] = 100 * (1 - met['MSE'] / pers)
met.round(5).to_csv(f'{OUT}/metrics_causal.csv')
best = met[met['class'].isin(['Single', 'Hybrid', 'STL'])]['MSE'].idxmin()
bestF = met[met['class'] == 'Frugal']['MSE'].idxmin()
eb = y - ALL[best]
D = {k: dict(zip(('DM', 'p'), dm(eb, y - v))) for k, v in ALL.items() if k != best}
DM = pd.DataFrame(D).T; DM.round(5).to_csv(f'{OUT}/dm_best_vs_all.csv')
HP = {}
for k in R:
    for r in ('-ETS', '-SARIMA', '-TBATS'):
        if k.endswith(r) and k[:-len(r)] in R: HP[k] = dict(zip(('DM', 'p'), dm(y - R[k], y - R[k[:-len(r)]])))
HP = pd.DataFrame(HP).T; HP.round(5).to_csv(f'{OUT}/dm_hybrid_vs_primary.csv')
STP = {}
for k in S:
    if not k.startswith('STL-'): continue
    b = k.replace('STL-', '')
    if b in R: s_, p_ = dm(y - S[k], y - R[b]); STP[k] = dict(DM=s_, p=p_, dMSE=np.mean((y - S[k]) ** 2) - np.mean((y - R[b]) ** 2))
STP = pd.DataFrame(STP).T; STP.round(5).to_csv(f'{OUT}/dm_stl_vs_raw.csv')
# best complex vs best frugal and vs each frugal
s_, p_ = dm(eb, y - ALL[bestF])
summary = dict(best=best, bestF=bestF, dm_best_vs_bestF=(s_, p_), mase_den=den, n_complex=len(COMPLEX))
# categorical skill
def cats(v): return pd.cut(v, EDGES, labels=False, right=False).astype(int)
cy = cats(y); CSK = {}
for k in [best, bestF, 'XGBX', 'GRUX', 'SARIMAX', 'Ridge-X-SARIMA', 'Persistence', 'Seasonal naive']:
    if k not in ALL: continue
    cp = cats(ALL[k]); hy, hp = y >= 29, ALL[k] >= 29
    CSK[k] = dict(acc=accuracy_score(cy, cp), within1=np.mean(np.abs(cy - cp) <= 1), f1_macro=f1_score(cy, cp, average='macro'),
                  kappa_w=cohen_kappa_score(cy, cp, weights='quadratic'), POD29=(hy & hp).sum() / hy.sum(),
                  FAR29=(~hy & hp).sum() / max(hp.sum(), 1), CSI29=(hy & hp).sum() / (hy | hp).sum())
CSK = pd.DataFrame(CSK).T; CSK.round(4).to_csv(f'{OUT}/category_skill.csv')
summary['n_ge29_test'] = int((y >= 29).sum())
# rolling conformal intervals for the best model (initialised with calibration residuals of its primary learner)
prim = best.replace('STL-', '').split('-')[0].rstrip('X') if best.split('-')[0] != 'SARIMAX' else 'XGB'
e = y - ALL[best]; buf0 = list(np.abs(np.load(f'{OUT}/calres_raw_B_{prim}.npy'))[-2920:])
half = {}; cover = {}
for a in (0.10, 0.05):
    h = []; buf = list(buf0)
    for t in range(len(e)): h.append(np.quantile(buf[-2920:], 1 - a)); buf.append(abs(e[t]))
    h = np.array(h); half[a] = h; cover[f'{int((1-a)*100)}%'] = dict(coverage=float(np.mean(np.abs(e) <= h)), mean_width=float(np.mean(2 * h)))
summary['conformal'] = cover
seas = df['Season'].values[TEST0:]
summary['conformal_by_season'] = {s_: float(np.mean(np.abs(e[seas == s_]) <= half[0.05][seas == s_])) for s_ in np.unique(seas)}
summary['rmse_by_season'] = {s_: float(np.sqrt(np.mean(e[seas == s_] ** 2))) for s_ in np.unique(seas)}
hr = idx.hour; summary['rmse_by_hour'] = {int(h_): float(np.sqrt(np.mean(e[hr == h_] ** 2))) for h_ in np.unique(hr)}
# scenario A (perfect prognosis) vs causal for the same configurations (A values: published Supplementary Table S2)
A = pd.read_csv(os.path.join(os.path.dirname(__file__), 'metrics_A_published.csv'), index_col=0)  # perfect-prognosis results (Supplementary Tables S5-S6)
comp = pd.DataFrame({'A_RMSE': A['RMSE'], 'B_RMSE': met['RMSE'], 'A_MSE': A['MSE'], 'B_MSE': met['MSE']}).dropna()
comp['MSE_change_%'] = 100 * (comp.B_MSE / comp.A_MSE - 1); comp.round(4).to_csv(f'{OUT}/scenario_A_vs_B.csv')
fA = pd.DataFrame({k: metrics(y, v, den) for k, v in FA.items()}).T; fA.round(5).to_csv(f'{OUT}/metrics_frugal_A.csv')
summary['A_best_rmse'] = float(A['RMSE'].min()); summary['A_best'] = A['RMSE'].idxmin()
json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1, default=float)
print(met.sort_values('MSE').round(4).head(25).to_string()); print(json.dumps(summary, indent=1, default=float)[:2500])

# ------------------------------------------------------------------ Figure: forecast skill (causal)
fig = plt.figure(figsize=(7.4, 5.6)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1], hspace=.45, wspace=.75)
ax = fig.add_subplot(gs[0, :]); w0, w1 = pd.Timestamp('2024-04-10'), pd.Timestamp('2024-05-10'); m = (idx >= w0) & (idx < w1)
ax.fill_between(idx[m], ALL[best][m] - half[0.05][m], ALL[best][m] + half[0.05][m], color='#9ecae1', alpha=.6, lw=0, label='95% conformal interval')
ax.plot(idx[m], y[m], color='k', lw=1, label='Observed'); ax.plot(idx[m], ALL[best][m], color='#d94801', lw=1, ls='--', label=best)
ax.plot(idx[m], ALL[bestF][m], color='#238b45', lw=.8, alpha=.8, label=f'{bestF} (best frugal)')
ax.plot(idx[m], ALL['Persistence'][m], color='#6a51a3', lw=.7, alpha=.6, label='Persistence')
ax.axhline(29, color='#a50f15', lw=.6, ls=':'); ax.text(idx[m][2], 29.15, 'Severe discomfort (29 °C)', fontsize=6, color='#a50f15')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b %Y')); ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
ax.set_ylabel('DI (°C)'); ax.legend(ncol=5, fontsize=6, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0))
ax.set_title('a', loc='left', fontweight='bold', x=-.07)
ax2 = fig.add_subplot(gs[1, 0]); ax2.hexbin(y, ALL[best], gridsize=45, cmap='Blues', mincnt=1, bins='log', linewidths=0)
ax2.plot([10, 34], [10, 34], 'k-', lw=.6); ax2.set_xlabel('Observed DI (°C)'); ax2.set_ylabel('Forecast DI (°C)')
ax2.text(11, 31.5, f"R² = {met.loc[best,'R2']:.3f}\nRMSE = {met.loc[best,'RMSE']:.3f}", fontsize=6.5)
ax2.set_title('b', loc='left', fontweight='bold', x=-.3)
ax3 = fig.add_subplot(gs[1, 1]); col = {'Reference': '#9e9ac8', 'Frugal': '#41ab5d', 'Single': '#2171b5', 'Hybrid': '#d94801', 'STL': '#bdbdbd'}
mm = met.copy(); mm['tt'] = (mm['fit_s'] + mm['pred_s']).clip(lower=0.01)
for c_, g in mm.groupby('class'):
    ax3.scatter(g['tt'], g['RMSE'], s=10 if c_ != 'STL' else 6, color=col[c_], label=c_, alpha=.85, edgecolor='none', zorder=3 if c_ != 'STL' else 2)
for k in [best, bestF, 'Persistence']:
    ax3.annotate(k, (mm.loc[k, 'tt'], mm.loc[k, 'RMSE']), fontsize=5.5, xytext=(3, 3), textcoords='offset points')
ax3.set_xscale('log'); ax3.set_xlabel('Training + inference time (s)'); ax3.set_ylabel('RMSE (°C)'); ax3.set_ylim(0.6, 1.55)
off = mm[mm['RMSE'] > 1.55]
if len(off): ax3.text(0.02, 0.97, 'off scale: ' + ', '.join(f"{k} ({v:.2f})" for k, v in off['RMSE'].items()), transform=ax3.transAxes, fontsize=5, va='top')
ax3.legend(fontsize=5.5, frameon=False, loc='upper right', bbox_to_anchor=(1.02, 0.93), handletextpad=.2); ax3.set_title('c', loc='left', fontweight='bold', x=-.4)
ax4 = fig.add_subplot(gs[1, 2]); hrs = sorted(summary['rmse_by_hour'])
ax4.plot(hrs, [summary['rmse_by_hour'][h] for h in hrs], 'o-', color='#d94801', ms=3, label=best)
for k, c_, mk in ((bestF, '#41ab5d', '^'), ('Persistence', '#9e9ac8', 's')):
    ek = y - ALL[k]; ax4.plot(hrs, [np.sqrt(np.mean(ek[hr == h] ** 2)) for h in hrs], mk + '-', color=c_, ms=3, label=k)
ax4.set_xticks(hrs); ax4.set_xticklabels([f'{h:02d}' for h in hrs], fontsize=6.5); ax4.set_xlabel('Hour (UTC)'); ax4.set_ylabel('RMSE (°C)')
ax4.legend(fontsize=5.5, frameon=False); ax4.set_title('d', loc='left', fontweight='bold', x=-.3)
fig.savefig(f'{FIG}/fig_forecast.png', dpi=300, bbox_inches='tight'); plt.close(fig)
