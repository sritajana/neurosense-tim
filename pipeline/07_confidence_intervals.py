# =====================================================================================================
# NeuroSense · 95% CONFIDENCE INTERVALS for every PADS nested-CV result   (ONE CELL, runs in ~1 minute)
# -----------------------------------------------------------------------------------------------------
# Trains NOTHING. It only reads the result files your earlier runs already saved in Google Drive:
#   22_Stacking_*/outer_fold_results.csv  + outer_fold_predictions.csv  (watch-only, questionnaire, stacked)
#   24_CheckV2_*/nested_cv_results.csv                                   (one-wrist app model)
#   17_MaxPADS_*/tables/outer_fold_results.csv + outer_fold_predictions.csv (larger watch-only model)
# For each model it reports:
#   (a) mean over the 15 outer folds with a 95% CI from the Nadeau-Bengio corrected resampled t-test
#       (widens the CI because CV folds overlap - this is the honest one to put in the paper)
#   (b) participant-level bootstrap 95% CI of the pooled out-of-fold AUC (2,000 resamples, seed 42)
# Writes everything to a NEW folder 25_CIs_<timestamp>. Nothing is overwritten.
# =====================================================================================================
import os, glob, datetime, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
try:
    from google.colab import drive
    if not os.path.exists('/content/drive/MyDrive'): drive.mount('/content/drive')
except ImportError:
    pass
ROOT = '/content/drive/MyDrive/NeuroSense_BIOCLITE_Validation'
OUT = f'{ROOT}/25_CIs_{datetime.datetime.now():%Y%m%d_%H%M%S}'; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(42)

def nb_ci(v, test_frac=0.2):
    """Nadeau & Bengio (2003) corrected resampled t interval for k-fold x r-repeat CV scores."""
    v = np.asarray(v, float); v = v[~np.isnan(v)]; n = len(v)
    if n < 2: return np.nan, np.nan, np.nan
    m, s2 = v.mean(), v.var(ddof=1)
    se = np.sqrt((1 / n + test_frac / (1 - test_frac)) * s2)
    t = stats.t.ppf(0.975, n - 1)
    return m, m - t * se, min(1.0, m + t * se)

def boot_auc(y, p, B=2000):
    y, p = np.asarray(y), np.asarray(p); a = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2: a.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), np.percentile(a, 2.5), np.percentile(a, 97.5)

def fmt(m, lo, hi, pct=True):
    k = 100 if pct else 1; d = 1 if pct else 3
    return f'{m*k:.{d}f} ({lo*k:.{d}f}-{hi*k:.{d}f})'

ROWS = []
def add(run, model, R, bacol, P=None, pcol=None):
    r = {'run_folder': os.path.basename(run), 'model': model, 'n_folds': len(R)}
    r['balanced_acc % (95% CI, corrected t)'] = fmt(*nb_ci(R[bacol]))
    r['AUC (95% CI, corrected t)'] = fmt(*nb_ci(R['AUC']), pct=False)
    for c in ('sensitivity', 'specificity', 'accuracy'):
        if c in R: r[f'{c} % (95% CI)'] = fmt(*nb_ci(R[c]))
    if P is not None:
        aucs = []
        for _, g in P.groupby('repeat'): aucs.append(boot_auc(g['y'], g[pcol]))
        a = np.mean(aucs, axis=0)
        r['pooled OOF AUC (bootstrap 95% CI, mean over repeats)'] = fmt(*a, pct=False)
    ROWS.append(r)

# ---- 22_Stacking: watch-only ('movement'), questionnaire, stacked ----
for run in sorted(glob.glob(f'{ROOT}/22_Stacking_*')):
    fr, fp = f'{run}/outer_fold_results.csv', f'{run}/outer_fold_predictions.csv'
    if not os.path.exists(fr): continue
    R = pd.read_csv(fr); P = pd.read_csv(fp) if os.path.exists(fp) else None
    R = R[R.test_set == 'full']
    for m in R.model.unique():
        add(run, f'stacking run: {m}', R[R.model == m], 'balanced_acc', P, f'p_{m}' if P is not None and f'p_{m}' in P else None)
        if P is not None and f'p_{m}' not in P: ROWS[-1].pop('pooled OOF AUC (bootstrap 95% CI, mean over repeats)', None)

# ---- 24_CheckV2: one-wrist app model (fold-level only) ----
for run in sorted(glob.glob(f'{ROOT}/24_CheckV2_*')):
    f = f'{run}/nested_cv_results.csv'
    if not os.path.exists(f): continue
    R = pd.read_csv(f)
    for (feats, model, wr), g in R.groupby(['motion_features', 'model', 'wrists']):
        add(run, f'app run: {model} · {wr} · {feats}', g, 'balanced_acc')

# ---- 17_MaxPADS: larger watch-only model ----
for run in sorted(glob.glob(f'{ROOT}/17_MaxPADS_*')):
    fr, fp = f'{run}/tables/outer_fold_results.csv', f'{run}/tables/outer_fold_predictions.csv'
    if not os.path.exists(fr): continue
    R = pd.read_csv(fr); P = pd.read_csv(fp) if os.path.exists(fp) else None
    add(run, 'MaxPADS watch-only', R, 'balanced_accuracy', P, 'p')

# ---- 25_Upgrade: watch + LR/CatBoost questionnaire, re-stacked (the 89.9-92.0% runs) and PD vs DD ----
# these files hold the mean and SD over the 15 outer folds, which is all the corrected t interval needs
for run in sorted(glob.glob(f'{ROOT}/25_Upgrade_*')):
    for task in ('A_PD_vs_HC', 'C_PD_vs_DD'):
        f = f'{run}/tables/{task}_results.csv'
        if not os.path.exists(f): continue
        U = pd.read_csv(f)
        for _, u in U.iterrows():
            r = {'run_folder': os.path.basename(run), 'model': f'upgrade {task}: {u["model"]}', 'n_folds': 15}
            for col, lab, pct in (('bal', 'balanced_acc % (95% CI, corrected t)', True), ('auc', 'AUC (95% CI, corrected t)', False),
                                  ('sens', 'sensitivity % (95% CI)', True), ('spec', 'specificity % (95% CI)', True), ('acc', 'accuracy % (95% CI)', True)):
                if col in u and f'{col}_sd' in u:
                    m, sd = float(u[col]), float(u[f'{col}_sd']); n = 15
                    se = np.sqrt((1 / n + 0.25) * sd ** 2); t = stats.t.ppf(0.975, n - 1)
                    r[lab] = fmt(m, m - t * se, min(1.0, m + t * se), pct=pct)
            ROWS.append(r)

T = pd.DataFrame(ROWS)
pd.set_option('display.width', 300); pd.set_option('display.max_colwidth', 60); pd.set_option('display.max_columns', 20)
if T.empty:
    print('No saved result files found under', ROOT, '\nCheck that Google Drive is mounted and the run folders exist.')
else:
    print(T.to_string(index=False))
    T.to_csv(f'{OUT}/CONFIDENCE_INTERVALS.csv', index=False)
    print('\nSaved to', f'{OUT}/CONFIDENCE_INTERVALS.csv')
    pass
