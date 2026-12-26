"""SHAP for the causal (scenario B) XGBX learner (TreeSHAP) and GRUX (expected gradients); scenario A for comparison."""
import sys, os, pickle, json, warnings
import numpy as np, pandas as pd, shap, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__)); from prep import *
OUT = 'out'; FIG = 'fig'; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
def nice(scen):
    lagtxt = ' (t−1, 3 h earlier)' if scen == 'B' else ''
    return {'DI_lag_1': 'DI (t−1, 3 h)', 'DI_lag_3': 'DI (t−3, 9 h)', 'DI_lag_6': 'DI (t−6, 18 h)', 'Atmosphere': 'Pressure' + lagtxt,
            'Cloud': 'Cloud cover' + lagtxt, 'Rainfall': 'Rainfall' + lagtxt, 'Wind': 'Wind speed' + lagtxt, 'Hour': 'Hour of day',
            'Day': 'Day of month', 'Month': 'Month', 'Season_Spring': 'Season: spring', 'Season_Summer': 'Season: summer', 'Season_Winter': 'Season: winter'}
GROUP = {'DI_lag_1': 'Autoregressive DI', 'DI_lag_3': 'Autoregressive DI', 'DI_lag_6': 'Autoregressive DI', 'Atmosphere': 'Exogenous meteorology',
         'Cloud': 'Exogenous meteorology', 'Rainfall': 'Exogenous meteorology', 'Wind': 'Exogenous meteorology', 'Hour': 'Calendar', 'Day': 'Calendar',
         'Month': 'Calendar', 'Season_Spring': 'Calendar', 'Season_Summer': 'Calendar', 'Season_Winter': 'Calendar'}
res = {}
df = load()
for scen in ('B', 'A'):
    m = pickle.load(open(f'{OUT}/xgb_raw_{scen}.pkl', 'rb'))
    X, y = design(df, 'DI', scen); Xte = X.iloc[TEST0:]
    ex = shap.TreeExplainer(m); sv = ex(Xte.values); sv.feature_names = [nice(scen)[c] for c in X.columns]; S = sv.values
    imp = pd.Series(np.abs(S).mean(0), index=X.columns).sort_values(ascending=False)
    grp = pd.Series(np.abs(S).mean(0), index=X.columns).groupby(GROUP).sum()
    tab = pd.DataFrame(np.abs(S), columns=X.columns); tab['Season'] = df['Season'].iloc[TEST0:].values
    res[scen] = dict(base=float(ex.expected_value), imp=imp.round(4).to_dict(), group=(grp / grp.sum()).round(4).to_dict(),
                     additivity=float(np.max(np.abs(S.sum(1) + ex.expected_value - m.predict(Xte.values)))),
                     by_season=tab.groupby('Season')[['Atmosphere', 'Cloud', 'Rainfall', 'Wind', 'DI_lag_1']].mean().round(4).to_dict(),
                     p_max=float(S[:, list(X.columns).index('Atmosphere')].max()), rain_min=float(S[:, list(X.columns).index('Rainfall')].min()),
                     cloud_min=float(S[:, list(X.columns).index('Cloud')].min()), wind_min=float(S[:, list(X.columns).index('Wind')].min()))
    np.save(f'{OUT}/shap_{scen}.npy', S)
    if scen != 'B': continue
    fig = plt.figure(figsize=(7.2, 3.6)); ax1 = fig.add_axes([0.24, 0.13, 0.40, 0.8])
    plt.sca(ax1); shap.plots.beeswarm(sv, max_display=13, show=False, plot_size=None, color_bar=True)
    ax1.set_xlabel('SHAP value (contribution to DI, °C)', fontsize=8); ax1.tick_params(labelsize=7.2)
    ax1.set_title('a  Local contributions (test set)', loc='left', fontsize=9, fontweight='bold')
    ax2 = fig.add_axes([0.80, 0.13, 0.18, 0.8]); g = (grp / grp.sum() * 100).sort_values()
    ax2.barh(g.index, g.values, color=['#9aa5b1', '#2b6cb0', '#c05621'][:len(g)])
    for i, v in enumerate(g.values): ax2.text(v + 1, i, f'{v:.1f}%', va='center', fontsize=7.5)
    ax2.set_xlim(0, 110); ax2.set_xlabel('Share of mean |SHAP| (%)', fontsize=8); ax2.tick_params(labelsize=7.2)
    ax2.set_title('b  Feature groups', loc='left', fontsize=9, fontweight='bold')
    fig.savefig(f'{FIG}/fig_shap_global.png', dpi=300); plt.close(fig)
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.5), gridspec_kw=dict(wspace=0.55)); colvals = df['Month'].iloc[TEST0:].values
    for a, c in zip(axs, ['Atmosphere', 'Cloud', 'Rainfall', 'Wind']):
        j = list(X.columns).index(c); x = Xte[c].values
        sc = a.scatter(x, S[:, j], c=colvals, cmap='twilight_shifted', s=2, alpha=.6, rasterized=True); a.axhline(0, color='k', lw=.5)
        if c in ('Rainfall', 'Wind'): a.set_xscale('symlog', linthresh=1)
        a.set_xlabel({'Atmosphere': 'Pressure at t−1 (hPa)', 'Cloud': 'Cloud cover at t−1 (okta)', 'Rainfall': 'Rainfall at t−1 (mm)', 'Wind': 'Wind at t−1 (kt)'}[c], fontsize=7.5)
        a.tick_params(labelsize=7)
        if c == 'Cloud': a.set_xlim(-0.5, 8.5)
        if c in ('Rainfall', 'Wind'): a.set_xlim(left=0)
    axs[0].set_ylabel('SHAP value (°C)', fontsize=8)
    cb = fig.colorbar(sc, ax=axs, fraction=.02, pad=.01); cb.set_label('Month', fontsize=7); cb.ax.tick_params(labelsize=6)
    for i, a in enumerate(axs): a.set_title('abcd'[i], loc='left', fontweight='bold', fontsize=9)
    fig.savefig(f'{FIG}/fig_shap_dependence.png', dpi=300, bbox_inches='tight'); plt.close(fig)
    k = int(np.argmax(y.iloc[TEST0:].values))
    res['B']['extreme'] = dict(time=str(Xte.index[k]), obs=float(y.iloc[TEST0 + k]), pred=float(m.predict(Xte.values[k:k + 1])[0]),
                               contrib={c: round(float(S[k, i]), 3) for i, c in enumerate(X.columns)})
    shap.plots.waterfall(sv[k], max_display=9, show=False); plt.gcf().set_size_inches(6.4, 3.6); plt.tight_layout()
    plt.savefig(f'{FIG}/fig_shap_waterfall.png', dpi=300, bbox_inches='tight'); plt.close('all')
# expected-gradients SHAP for GRUX (causal)
import torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
torch.manual_seed(42); np.random.seed(42); torch.set_num_threads(1); win = 6
X, y = design(df, 'DI', 'B'); Xtr, ytr, Xt = X.values[8:TEST0], y.values[8:TEST0], X.values[TEST0:]
sx = StandardScaler().fit(Xtr); sy = StandardScaler().fit(ytr.reshape(-1, 1))
A = sx.transform(Xtr).astype(np.float32); b = sy.transform(ytr.reshape(-1, 1)).astype(np.float32).ravel(); Bm = sx.transform(Xt).astype(np.float32)
def seq(M, head=None):
    M2 = M if head is None else np.vstack([head, M]); ii = np.arange(win - 1, len(M2)); return np.stack([M2[i - win + 1:i + 1] for i in ii])
Atr = seq(A); btr = b[win - 1:]; Ate = seq(Bm, A[-(win - 1):])
class Net(nn.Module):
    def __init__(s): super().__init__(); s.r = nn.GRU(A.shape[1], 50, num_layers=2, batch_first=True, dropout=0.1); s.o = nn.Linear(50, 1)
    def forward(s, x): h, _ = s.r(x); return s.o(h[:, -1])
net = Net(); nv = int(.1 * len(Atr)); Xt_, yt_, Xv_, yv_ = map(torch.tensor, (Atr[:-nv], btr[:-nv], Atr[-nv:], btr[-nv:]))
opt = torch.optim.Adam(net.parameters(), lr=1e-3); L = nn.MSELoss(); best, bad = 1e9, 0
for ep in range(60):
    net.train(); perm = torch.randperm(len(Xt_))
    for i in range(0, len(perm), 256):
        j = perm[i:i + 256]; opt.zero_grad(); l = L(net(Xt_[j]).squeeze(-1), yt_[j]); l.backward(); opt.step()
    net.eval()
    with torch.no_grad(): vl = L(net(Xv_).squeeze(-1), yv_).item()
    if vl < best - 1e-5: best, bad, st = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
    else:
        bad += 1
        if bad >= 8: break
net.load_state_dict(st); net.eval()
with torch.no_grad(): p = sy.inverse_transform(net(torch.tensor(Ate)).numpy()).ravel()
rng = np.random.default_rng(42); bg = torch.tensor(Atr[rng.choice(len(Atr), 300, replace=False)]); sel = rng.choice(len(Ate), 1500, replace=False)
sv = shap.GradientExplainer(net, bg).shap_values(torch.tensor(Ate[sel]), nsamples=200)
sv = np.asarray(sv).reshape(len(sel), win, A.shape[1]) * sy.scale_[0]
imp_f = np.abs(sv.sum(1)).mean(0); imp_s = np.abs(sv).sum(2).mean(0); cols = list(X.columns)
G = {g: [c for c in cols if GROUP[c] == g] for g in set(GROUP.values())}
res['GRU_B'] = dict(test_mse=float(np.mean((y.values[TEST0:] - p) ** 2)), group={g: float(sum(imp_f[cols.index(c)] for c in cs) / imp_f.sum()) for g, cs in G.items()},
                    step_share={f't-{win-1-i}': float(v / imp_s.sum()) for i, v in enumerate(imp_s)})
json.dump(res, open(f'{OUT}/xai.json', 'w'), indent=1, default=str)
print(json.dumps({k: (v['group'] if 'group' in v else v) for k, v in res.items()}, indent=1, default=str))
