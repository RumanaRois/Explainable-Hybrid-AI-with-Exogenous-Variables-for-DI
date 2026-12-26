import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5})
fig, ax = plt.subplots(figsize=(7.4, 5.0)); ax.set_xlim(0, 100); ax.set_ylim(0, 68); ax.axis('off')
def box(x, y, w, h, title, body, fc, ec='#33415c'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec=ec, lw=.8))
    ax.text(x + w / 2, y + h - 1.6, title, ha='center', va='top', fontweight='bold', fontsize=7.6)
    ax.text(x + w / 2, y + h - 5.0, body, ha='center', va='top', fontsize=6.2, linespacing=1.3)
def arr(x1, y1, x2, y2): ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='-|>', color='#33415c', lw=.9))
C1, C2, C3, C4, C5 = '#e8eef7', '#fdf0e1', '#e6f4ea', '#f3e8f7', '#fff7d6'
box(1, 50, 30, 16, '1  Data (BMD, Dhaka)', '3-hourly T, RH, rainfall, pressure,\ncloud cover and wind speed\nJan 2014 – Oct 2025 (n = 34,576)', C1)
box(35, 50, 30, 16, '2  Inputs at issue time t−1', 'DI lags (3, 9, 18 h); exogenous\nvariables observed at t−1 (causal);\ncalendar terms known in advance\n[upper bound: exogenous at t]', C1)
box(69, 50, 30, 16, '3  Chronological split', 'Fitting: Jan 2014 – Jul 2021\nCalibration: Jul 2021 – Jun 2023\nTest: Jun 2023 – Oct 2025\n(6,916 one-step forecasts)', C1)
box(1, 26, 30, 19, 'Stage 1: primary learner (X)', 'exogenous inputs:\nDTX, RFX, XGBX, SVRX, ANNX,\nLSTMX, GRUX, FPX or SARIMAX\n(raw DI or STL-adjusted DI)', C2)
box(35, 26, 30, 19, 'Stage 2: residual learner', 'error term only, updated one\nstep ahead with past residuals:\nETS · SARIMA · TBATS (ML–TS)\nor ML/DL learner (TS–ML)', C2)
box(69, 26, 30, 19, 'Benchmarks', 'references: persistence, seasonal naive\nfrugal: climatology, smart persistence,\nCLIPER, SES, Holt–Winters, Theta,\nAR, ARMA, periodic AR, kNN, ELM,\nOLS/Ridge/Lasso-X, ELM-X, LightGBM-X,\nRidge-X–SARIMA', C5)
box(1, 1, 47, 19, 'Evaluation (all forecasts strictly causal)', 'MSE, RMSE, MAE, MAPE, MASE, R²; skill vs persistence\nDiebold–Mariano tests (HAC); training/inference time\nDI-category skill (accuracy, κ, POD/FAR/CSI at 29 °C)\nrolling conformal 90%/95% prediction intervals\n82 configurations (raw + STL) vs 17 frugal benchmarks', C3)
box(52, 1, 47, 19, 'Explainable AI (SHAP)', 'TreeSHAP attributions of XGBX (exact, additive)\nexpected-gradients SHAP of GRUX\nglobal importance & feature-group shares\ndependence on lagged pressure, cloud, rain, wind\nlocal explanation of the most extreme event', C4)
arr(31.8, 58, 34.2, 58); arr(65.8, 58, 68.2, 58); arr(31.8, 35.5, 34.2, 35.5)
ax.annotate('', (16, 45.8), (84, 49.5), arrowprops=dict(arrowstyle='-|>', color='#33415c', lw=.9, connectionstyle='angle,angleA=180,angleB=90,rad=0'))
arr(84, 49.4, 84, 45.8)
arr(24.5, 25.2, 24.5, 20.6); arr(75.5, 25.2, 75.5, 20.6)
fig.savefig('fig/fig_framework.png', dpi=300, bbox_inches='tight')
