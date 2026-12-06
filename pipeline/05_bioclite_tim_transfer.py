# =====================================================================================================
# NeuroSense · TASK-MATCHED MODEL · ONE COLAB CELL
# -----------------------------------------------------------------------------------------------------
# Finding from the task check: when tasks are matched by movement intensity, PD-vs-healthy effects point the
# SAME way on both watches (still tasks: 7/7 features), but mixing all tasks flips them (3/7).
# So: build features SEPARATELY per task-intensity block and train/test only on matched blocks.
#   E0 : current harmonised 35 (all tasks mixed)           ← baseline
#   S  : still-task block (17 features)                     ← tremor signature
#   V  : vigorous-task block (17 features)                  ← slowness / bradykinesia signature
#   S+V: both blocks side by side (34 features)             ← proposed task-matched model
# Task groups are made WITHOUT labels: each dataset's tasks ranked by median gyro_mean, split into thirds
# (exactly the rule used in the task check). The 'moderate' third is not used (it did not match: 1/7).
# HONESTY NOTE: this hypothesis came from looking at both datasets, so this run is a consistency check,
# not independent proof. Independent proof needs a third dataset.
# Reads saved 11_Combined tables. Writes to a NEW folder 15_TaskMatched_<timestamp>.
# =====================================================================================================
import os, sys, glob, json, datetime, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
try:
    from google.colab import drive
    if not os.path.exists('/content/drive/MyDrive'): drive.mount('/content/drive')
except ImportError:
    pass
ROOT = '/content/drive/MyDrive/NeuroSense_BIOCLITE_Validation'
RUN = sorted(glob.glob(f'{ROOT}/11_Combined_*/models/C_Combined_bundle.joblib'))[-1].rsplit('/models', 1)[0]
SEED, TEST_SIZE, N_BOOT, REPEATS = 42, 0.20, 2000, int(os.environ.get('NS_REPEATS', 20))
OUT = f'{ROOT}/15_TaskMatched_{datetime.datetime.now():%Y%m%d_%H%M%S}'; os.makedirs(f'{OUT}/models', exist_ok=False)
sys.modules.pop('neurosense_pipeline', None); sys.path.insert(0, f'{RUN}/models'); import neurosense_pipeline as NP
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import norm
import joblib
def banner(t): print('\n' + '=' * 100 + '\n' + t + '\n' + '=' * 100)
print('reads', RUN, '\nwrites', OUT)

# =====================================================================================================
banner('STEP 1 · TASK BLOCKS (label-free) and per-person features per block')
# =====================================================================================================
T = f'{RUN}/tables'
P = pd.read_csv(glob.glob(f'{T}/PADS_recording_features_*.csv')[0]); P['participant'] = P.participant.astype(int).astype(str); P['task_name'] = P.task
B = pd.read_csv(glob.glob(f'{T}/BIOCLITE_recording_features_*.csv')[0]); B['participant'] = B.participant.astype(str); B['task_name'] = B.exercise
DATA = pd.read_csv(f'{T}/participant_features_ALL.csv', dtype={'participant': str}).set_index('participant')
REC = NP.REC_FEATURES
def blocks(df, name):
    med = df.groupby('task_name').gyro_mean.median()
    g = pd.qcut(med.rank(method='first'), 3, labels=['still', 'moderate', 'vigorous'])
    for lvl in ('still', 'vigorous'): print(f'{name:8s} {lvl:8s}: {", ".join(t for t in med.sort_values().index if g[t] == lvl)}')
    return df.assign(block=df.task_name.map(g))
P, B = blocks(P, 'PADS'), blocks(B, 'BIOCLITE')
def block_feats(df, lvl):
    x = df[df.block == lvl].groupby('participant')[REC].mean(); x.columns = [f'{lvl}__{c}' for c in x.columns]; return x
X = pd.concat([pd.concat([block_feats(P, l) for l in ('still', 'vigorous')], axis=1),
               pd.concat([block_feats(B, l) for l in ('still', 'vigorous')], axis=1)])
ALL = DATA.join(X, how='left')
S_F, V_F = [f'still__{c}' for c in REC], [f'vigorous__{c}' for c in REC]
SETS = {'E0 harmonised 35 (all tasks mixed)': NP.PART_FEATURES, 'S still-task block': S_F,
        'V vigorous-task block': V_F, 'S+V task-matched (proposed)': S_F + V_F}
PROP = 'S+V task-matched (proposed)'
print(ALL.groupby('dataset')[S_F[0]].apply(lambda s: s.notna().sum()).rename('people with still-task data').to_string())

# =====================================================================================================
banner('STEP 2 · ZERO-SHOT CROSS-WATCH (primary): train on one watch, test on the other')
# =====================================================================================================
def weights(df):
    k = df.y.astype(str); return (len(df) / (k.nunique() * k.map(k.value_counts()))).to_numpy(float)
def pipe(f, C): return Pipeline([('dom', NP.DomainStandardiser(f)), ('m', LogisticRegression(C=C, max_iter=5000))])
def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p); j = tpr - fpr; b = np.flatnonzero(j == j.max())
    return float(np.clip(thr[b[np.argmin(np.abs(thr[b] - .5))]], 1e-6, 1 - 1e-6))
def fit(tr, f, seed):
    X_, y = tr[f + ['dataset']], tr.y.to_numpy(); best = None
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X_, y))
    for C in (0.01, 0.1, 1.0):
        oof = np.zeros(len(y))
        for a, b in folds:
            m = pipe(f, C); m.fit(X_.iloc[a], y[a], m__sample_weight=weights(tr.iloc[a])); oof[b] = m.predict_proba(X_.iloc[b])[:, 1]
        s = roc_auc_score(y, oof)
        if best is None or s > best[0]: best = (s, C, youden(y, oof))
    m = pipe(f, best[1]); m.fit(X_, y, m__sample_weight=weights(tr)); return m, best[2]
def mets(y, p, thr):
    y = np.asarray(y, int); pr = np.asarray(p) >= thr
    tp, fn, tn, fp = int((pr & (y == 1)).sum()), int((~pr & (y == 1)).sum()), int((~pr & (y == 0)).sum()), int((pr & (y == 0)).sum())
    se, sp = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return {'AUC': roc_auc_score(y, p) if len(set(y)) == 2 else np.nan, 'balanced_acc': (se + sp) / 2, 'sensitivity': se,
            'specificity': sp, 'accuracy': (tp + tn) / len(y), 'TP': tp, 'FN': fn, 'TN': tn, 'FP': fp, 'threshold': thr}
def delong(y, s1, s2):
    y = np.asarray(y, int); pos, neg = y == 1, y == 0
    def c(s):
        X_, Y_ = s[pos], s[neg]; V = (X_[:, None] > Y_[None]) + .5 * (X_[:, None] == Y_[None]); return V.mean(), V.mean(1), V.mean(0)
    a1, v10, v01 = c(np.asarray(s1)); a2, w10, w01 = c(np.asarray(s2))
    S = np.cov(np.vstack([v10, w10])) / pos.sum() + np.cov(np.vstack([v01, w01])) / neg.sum()
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]; return 2 * (1 - norm.cdf(abs((a1 - a2) / np.sqrt(var)))) if var > 0 else 1.0
def boot(y, p, ref=None):
    rng = np.random.default_rng(SEED); y = np.asarray(y, int); i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0); A, D = [], []
    for _ in range(N_BOOT):
        s = np.r_[rng.choice(i1, i1.size), rng.choice(i0, i0.size)]; A.append(roc_auc_score(y[s], p[s]))
        if ref is not None: D.append(A[-1] - roc_auc_score(y[s], ref[s]))
    return np.percentile(A, [2.5, 97.5]), (np.percentile(D, [2.5, 97.5]) if D else (np.nan, np.nan))
ZS, ZP, ZM = [], {}, {}
for src, tgt in (('PADS', 'BIOCLITE'), ('BIOCLITE', 'PADS')):
    tr, te = ALL[ALL.dataset == src], ALL[ALL.dataset == tgt]
    for name, f in SETS.items():
        m, thr = fit(tr, f, SEED); m.named_steps['dom'].add_domain(tgt, te[f], min_n=20)
        p = m.predict_proba(te[f + ['dataset']])[:, 1]; ZP[(src, name)] = p; ZM[(src, name)] = (m, thr)
    y = te.y.values; ref = ZP[(src, 'E0 harmonised 35 (all tasks mixed)')]
    for name in SETS:
        ci, dci = boot(y, ZP[(src, name)], None if name.startswith('E0') else ref)
        ZS.append({'direction': f'{src} → {tgt}', 'feature_set': name, **mets(y, ZP[(src, name)], ZM[(src, name)][1]),
                   'AUC_95CI': '%.3f–%.3f' % tuple(ci), 'ΔAUC_vs_E0_95CI': '—' if name.startswith('E0') else '%+.3f to %+.3f' % tuple(dci),
                   'DeLong_p_vs_E0': np.nan if name.startswith('E0') else delong(y, ZP[(src, name)], ref)})
ZS = pd.DataFrame(ZS); ZS.to_csv(f'{OUT}/ZERO_SHOT_task_matched.csv', index=False)
print(ZS[['direction', 'feature_set', 'AUC', 'AUC_95CI', 'ΔAUC_vs_E0_95CI', 'DeLong_p_vs_E0', 'balanced_acc',
          'sensitivity', 'specificity', 'TP', 'FN', 'TN', 'FP']].round(3).to_string(index=False))
r = ZS[(ZS.direction == 'PADS → BIOCLITE') & (ZS.feature_set == PROP)].iloc[0]
ok = float(r.AUC_95CI.split('–')[0]) > 0.5
print(f'\nPRIMARY (PADS → BIOCLITE, task-matched): AUC {r.AUC:.3f} [{r.AUC_95CI}] · vs E0 p = {r.DeLong_p_vs_E0:.3f} · '
      f'{"ABOVE CHANCE (whole CI > 0.5)" if ok else "NOT clearly above chance"}')

# =====================================================================================================
banner(f'STEP 3 · WITHIN-WATCH: same {REPEATS} repeated 80:20 splits as 11_Combined (does matching cost accuracy?)')
# =====================================================================================================
STRAT = DATA.dataset + '_' + DATA.y.astype(str); rows = []
for rr in range(REPEATS):
    tri, tei = train_test_split(DATA.index.to_numpy(), test_size=TEST_SIZE, random_state=SEED + 1000 + rr, stratify=STRAT)
    for ds in ('PADS', 'BIOCLITE'):
        tr = ALL.loc[tri]; tr = tr[tr.dataset == ds]; te = ALL.loc[tei]; te = te[te.dataset == ds]
        for name, f in SETS.items():
            m, thr = fit(tr, f, SEED + 1000 + rr); rows.append({'split': rr, 'dataset': ds, 'feature_set': name,
                                                               **mets(te.y.values, m.predict_proba(te[f + ['dataset']])[:, 1], thr)})
W = pd.DataFrame(rows); W.to_csv(f'{OUT}/WITHIN_WATCH_splits.csv', index=False)
q = lambda x: f'{np.nanmean(x):.3f} [{np.nanpercentile(x, 2.5):.3f}–{np.nanpercentile(x, 97.5):.3f}]'
print(W.groupby(['dataset', 'feature_set'])[['AUC', 'balanced_acc', 'sensitivity', 'specificity']].agg(q).to_string())

# =====================================================================================================
banner('STEP 4 · WHAT THE MODEL USES (trained on all PADS) + save it')
# =====================================================================================================
m, thr = ZM[('PADS', PROP)]
coef = pd.Series(m.named_steps['m'].coef_[0], index=SETS[PROP]).sort_values(key=np.abs, ascending=False)
print('largest weights (log-odds per 1 SD; + = pushes towards PD):'); print(coef.head(12).round(3).to_string())
coef.to_csv(f'{OUT}/coefficients_task_matched_PADS.csv')
joblib.dump({'model': m, 'threshold': thr, 'features': SETS[PROP], 'trained_on': 'PADS',
             'task_rule': 'label-free thirds by median gyro_mean per dataset; still + vigorous blocks',
             'pipeline_module_dir': f'{RUN}/models'}, f'{OUT}/models/TaskMatched_trained_on_PADS.joblib')
fig, ax = plt.subplots(figsize=(9, 4.5)); z = ZS[ZS.direction == 'PADS → BIOCLITE']
lo = z.AUC_95CI.str.split('–').str[0].astype(float); hi = z.AUC_95CI.str.split('–').str[1].astype(float)
ax.errorbar(z.AUC, range(len(z)), xerr=[z.AUC - lo, hi - z.AUC], fmt='o', capsize=4)
ax.set_yticks(range(len(z))); ax.set_yticklabels(z.feature_set); ax.axvline(.5, ls='--', c='k', lw=1)
ax.set(xlabel='AUC on BIOCLITE (trained on PADS only, never saw BIOCLITE labels)', title='Zero-shot transfer: mixed vs task-matched features')
plt.tight_layout(); plt.savefig(f'{OUT}/zero_shot_task_matched.png', dpi=150); plt.show()
print(f'\nDONE · everything in {OUT}')
