# =====================================================================================================
# NeuroSense · SENSITIVITY CHECK · how many task blocks? (2, 3, 4, 5)       ONE COLAB CELL, CPU, ~10-20 min
# -----------------------------------------------------------------------------------------------------
# A reviewer will ask: "why thirds?" This cell answers it. It re-runs the Monipar and BioStamp tests
# exactly as before (Parts 1-2, same code), then repeats them with the tasks split into 2, 3, 4 and 5
# intensity blocks (stillest block + most vigorous block). K = 3 must reproduce the original results
# (Monipar 0.918, BioStamp 0.720) - that is the built-in check that nothing changed.
# THIS IS A POST-HOC ANALYSIS. It cannot change the pre-specified results; it only shows how sensitive
# they are to the choice of three blocks. Report it as such.
# New output folders; nothing overwritten. Fixed seeds. Research use only, not a diagnosis.
# =====================================================================================================
# =====================================================================================
# NeuroSense · ALL-IN-ONE: Monipar test -> BioStamp test -> ROC curves for both (ONE Colab cell)
# Paste everything into ONE new cell and run it. ~10-15 min (the PADS file scan is the slow part).
# Part 1 and 2 are exactly the earlier Monipar and BioStamp cells (same seeds, same results, new
# output folders, nothing overwritten). Part 3 only plots the predictions; nothing is retrained.
# =====================================================================================


# #####################################################################################
# PART 1 of 3 · Monipar (third cohort)
# #####################################################################################
# =====================================================================================================
# NeuroSense · THIRD-COHORT TEST (the "proof" for the paper) · PADS -> MONIPAR · ONE COLAB CELL (CPU, ~15-25 min)
# -----------------------------------------------------------------------------------------------------
# Question: does TASK-INTENSITY MATCHING (TIM) transfer to a cohort that played NO part in finding it?
#   Train: PADS (Apple Watch, 100 Hz, Germany, 355 people)     -> Test: MONIPAR (other smartwatch, 50 Hz, Spain/Portugal,
#   21 PD + 7 healthy, guided MDS-UPDRS-style exercises, weekly sessions). Monipar labels are used ONLY for scoring.
# Monipar has an accelerometer only, so every model here is ACCELEROMETER-ONLY (same features on both datasets).
#
# PRE-REGISTERED (written to PREREGISTRATION.json with a timestamp and hash BEFORE Monipar is loaded):
#   PRIMARY   TIM (still-task block + vigorous-task block) trained on PADS: AUC on Monipar with 95% CI lower bound > 0.5
#             AND higher AUC than the all-tasks-mixed model (E0).
#   SECONDARY TIM4 (still tasks, 4 tremor features). Sensitivity: supervised-only PD vs healthy; first session only.
#   Task blocks: each dataset's upper-limb tasks ranked by median movement intensity (no labels), split into thirds.
#   Monipar: only upper-limb exercises 1-6 are used (PADS has no gait / chair-rise); each person = mean over all sessions.
#
# Data: Monipar is CC BY 4.0 (Zenodo 8104853). Cite: Sigcha et al., Frontiers in Neurology 2023, 14:1326640.
# Writes NEW folder NeuroSense_BIOCLITE_Validation/23_ThirdCohort_<timestamp>/. Research use only, not a diagnosis.
# =====================================================================================================
import os, re, sys, glob, json, time, hashlib, datetime, subprocess, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
try:
    from google.colab import drive
    if not os.path.exists('/content/drive/MyDrive'): drive.mount('/content/drive')
except ImportError:
    pass
from scipy.signal import butter, filtfilt, periodogram
from scipy.io import loadmat
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve

DRIVE = os.environ.get('NS_DRIVE', '/content/drive/MyDrive')
ROOT = f'{DRIVE}/NeuroSense_BIOCLITE_Validation'
MON = os.environ.get('NS_MONIPAR_DIR', f'{DRIVE}/NeuroSense/raw_data/MONIPAR')
SEED, N_BOOT, N_SHUFFLE = 42, 2000, int(os.environ.get('NS_SHUFFLE', 200))
OUT = f'{ROOT}/23_ThirdCohort_{datetime.datetime.now():%Y%m%d_%H%M%S}'
for d in ('tables', 'figures'): os.makedirs(f'{OUT}/{d}', exist_ok=True)
def banner(t): print('\n' + '=' * 100 + '\n' + t + '\n' + '=' * 100)
print('writes', OUT)

# =====================================================================================================
banner('STEP 0 · pre-registration (written BEFORE Monipar is opened)')
# =====================================================================================================
PREREG = {'written_at': datetime.datetime.now().isoformat(), 'train': 'PADS (PD vs healthy, 355)', 'test': 'MONIPAR (21 PD, 7 healthy)',
          'primary': 'TIM (still+vigorous, accelerometer) trained on PADS: Monipar AUC 95% CI lower bound > 0.5 AND AUC(TIM) > AUC(E0)',
          'secondary': ['TIM4 still-task tremor features', 'supervised-only PD vs healthy', 'first session only', f'shuffled-label control x{N_SHUFFLE}'],
          'task_blocks': 'per dataset, upper-limb tasks ranked by median acc_std (label-free), thirds: still / moderate / vigorous',
          'monipar_tasks_used': [1, 2, 3, 4, 5, 6], 'person_score': 'mean of features over all sessions',
          'threshold': 'Youden J on PADS out-of-fold predictions (never tuned on Monipar)', 'seed': SEED}
s = json.dumps(PREREG, indent=1); PREREG['sha256'] = hashlib.sha256(s.encode()).hexdigest()
json.dump(PREREG, open(f'{OUT}/PREREGISTRATION.json', 'w'), indent=1)
print(s); print('sha256', PREREG['sha256'])

# =====================================================================================================
banner('STEP 1 · accelerometer-only harmonised features (identical code for both datasets)')
# =====================================================================================================
G, FS, TRIM, MIN_S = 9.80665, 50.0, 0.5, 4.0
FEATS = ['acc_mean', 'acc_std', 'acc_rms', 'acc_range', 'acc_p95', 'acc_dominant_freq', 'acc_log_power',
         'acc_tremor_share', 'acc_spectral_entropy', 'acc_log_jerk']
TIM4 = ['acc_tremor_share', 'acc_spectral_entropy', 'acc_log_jerk', 'acc_dominant_freq']
_trapz = getattr(np, 'trapezoid', None) or np.trapz
def acc_features(t, acc, unit):
    """t seconds, acc N x 3 in 'g' or 'm/s2' -> 10 features on a 50 Hz, gravity-free signal (or None)."""
    t = np.asarray(t, float); acc = np.asarray(acc, float); ok = np.isfinite(t) & np.isfinite(acc).all(1); t, acc = t[ok], acc[ok]
    o = np.argsort(t, kind='stable'); t, acc = t[o], acc[o]; k = np.r_[True, np.diff(t) > 0]; t, acc = t[k], acc[k]
    if len(t) < 50: return None
    fs = 1 / np.median(np.diff(t))
    if not np.isfinite(fs) or fs < 40: return None
    if unit == 'm/s2': acc = acc / G
    lp = min(20.0, 0.45 * fs); b, a = butter(2, [0.3, lp], btype='band', fs=fs); acc = filtfilt(b, a, acc, axis=0)
    grid = np.arange(t[0] + TRIM, t[-1] - TRIM, 1 / FS)
    if grid.size < MIN_S * FS: return None
    acc = np.column_stack([np.interp(grid, t, acc[:, j]) for j in range(3)]); m = np.linalg.norm(acc, axis=1)
    f = {'acc_mean': m.mean(), 'acc_std': m.std(), 'acc_rms': np.sqrt(np.mean(m ** 2)), 'acc_range': np.ptp(m), 'acc_p95': np.percentile(m, 95)}
    fr, p = periodogram(m, fs=FS); f['acc_dominant_freq'] = fr[1 + np.argmax(p[1:])]; f['acc_log_power'] = np.log(_trapz(p, fr) + 1e-12)
    fr, P = periodogram(acc, fs=FS, axis=0); P = P.sum(1); band = (fr >= 0.5) & (fr <= 20); trem = (fr >= 3.5) & (fr <= 7.5)
    tot = _trapz(P[band], fr[band])
    f['acc_tremor_share'] = _trapz(P[trem], fr[trem]) / tot if tot > 0 else np.nan
    q = P[band] / P[band].sum() if P[band].sum() > 0 else None
    f['acc_spectral_entropy'] = float(-(q[q > 0] * np.log(q[q > 0])).sum() / np.log(len(q))) if q is not None else np.nan
    f['acc_log_jerk'] = np.log(np.sqrt(np.mean((np.diff(acc, axis=0) * FS) ** 2)) + 1e-9)
    return f

# ---- PADS
lab = sorted(glob.glob(f'{DRIVE}/**/NeuroSense_Participant_Level_Dataset.csv', recursive=True))
if not lab: raise FileNotFoundError('NeuroSense_Participant_Level_Dataset.csv not found')
L = pd.read_csv(lab[0])
if 'target' not in L.columns: L['target'] = L['condition'].map({"Parkinson's": 1, 'Healthy': 0})
YP = L.set_index(L.participant.astype(int))['target'].astype(int)
TS = next(iter(glob.glob(f'{DRIVE}/NeuroSense/raw_data/**/movement/timeseries', recursive=True)), None)
if TS is None: raise FileNotFoundError('PADS .../movement/timeseries not found')
pat = re.compile(r'^(\d{3})_(.+)_(LeftWrist|RightWrist)\.txt$')
cache = [c for c in sorted(glob.glob(f'{ROOT}/23_ThirdCohort_*/tables/PADS_acc_features_v1.csv')) if not c.startswith(OUT)]
if cache:
    PR = pd.read_csv(cache[-1]); print('PADS features: reusing cache (read-only)', cache[-1])
else:
    files = [f for f in sorted(glob.glob(f'{TS}/*.txt')) if pat.match(os.path.basename(f)) and int(pat.match(os.path.basename(f)).group(1)) in YP.index]
    def one(fp):
        m = pat.match(os.path.basename(fp))
        try: d = pd.read_csv(fp, header=None).apply(pd.to_numeric, errors='coerce').dropna().to_numpy(float)
        except Exception: return None
        if d.shape[1] < 4: return None
        f = acc_features(d[:, 0], d[:, 1:4], 'g')
        return None if f is None else {'participant': int(m.group(1)), 'task': m.group(2), 'wrist': m.group(3), **f}
    t0 = time.time(); print(f'PADS: reading {len(files)} files (~10 min)…')
    with ThreadPoolExecutor(16) as ex: PR = pd.DataFrame([r for r in ex.map(one, files) if r])
    print(f'done in {time.time() - t0:.0f} s')
PR.to_csv(f'{OUT}/tables/PADS_acc_features_v1.csv', index=False)
print(f'PADS: {len(PR)} recordings · {PR.participant.nunique()} people · tasks {sorted(PR.task.unique())}')

# ---- MONIPAR (download into Drive once; CC BY 4.0)
banner('STEP 2 · Monipar: download (first time only) and read')
BASE = 'https://zenodo.org/records/8104853/files/'
NEED = {'MONIPAR_PD_SUPERVISED.mat': ('PD', 'supervised'), 'MONIPAR_PD_REMOTE.mat': ('PD', 'remote'),
        'MONIPAR_HEALTHYCONTROL.mat': ('HC', 'supervised')}
os.makedirs(MON, exist_ok=True)
for fn in list(NEED) + ['MONIPAR SUBJECTS DATA.xlsx', 'Monipar_README.txt']:
    if not os.path.exists(f'{MON}/{fn}'):
        print('downloading', fn)
        subprocess.run(['wget', '-q', '-O', f'{MON}/{fn}', BASE + fn.replace(' ', '%20') + '?download=1'], check=True)
def load_cells(path):
    try:
        M = loadmat(path, simplify_cells=False)
        key = 'Data' if 'Data' in M else [k for k in M if not k.startswith('__')][0]
        D = M[key]
        if D.dtype.names and 'Data' in D.dtype.names: D = D['Data'][0, 0]
        return [[D[i, j] for j in range(D.shape[1])] for i in range(D.shape[0])]
    except NotImplementedError:                                   # MATLAB v7.3 (HDF5)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'mat73'], check=True); import mat73
        D = mat73.loadmat(path); D = D.get('Data', D[[k for k in D][0]]); return D
MAP = {1: 'Resting', 2: 'PosturalTremor', 3: 'HandsToChest', 4: 'FingerTapping', 5: 'HandOpenClose', 6: 'PronationSupination'}
rows = []
for fn, (grp, setting) in NEED.items():
    cells = load_cells(f'{MON}/{fn}'); n_trials = 0
    for i, subj in enumerate(cells):
        for w, trial in enumerate(subj):
            a = np.asarray(trial, float) if trial is not None else np.empty((0, 0))
            if a.ndim != 2 or a.shape[0] < 100 or a.shape[1] < 5: continue
            n_trials += 1; lab_ = a[:, 4].astype(int)
            for code, name in MAP.items():
                idx = np.flatnonzero(lab_ == code)
                if idx.size == 0: continue
                runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1); run = max(runs, key=len)      # longest continuous segment
                f = acc_features(a[run, 0] / 1000.0, a[run, 1:4], 'm/s2')
                if f: rows.append({'participant': f'{grp}_{setting}_{i + 1:02d}', 'group': grp, 'setting': setting, 'week': w + 1, 'task': name, **f})
    print(f'{fn}: {len(cells)} subjects · {n_trials} sessions')
MR = pd.DataFrame(rows); MR.to_csv(f'{OUT}/tables/MONIPAR_acc_features_v1.csv', index=False)
YM = MR.groupby('participant').group.first().map({'PD': 1, 'HC': 0})
print(f'Monipar usable: {MR.participant.nunique()} people (PD {int(YM.sum())}, healthy {int((YM == 0).sum())}) · {len(MR)} task segments')

# =====================================================================================================
banner('STEP 3 · label-free task blocks and person-level feature sets')
# =====================================================================================================
def blocks(df, name):
    med = df.groupby('task').acc_std.median(); g = pd.qcut(med.rank(method='first'), 3, labels=['still', 'moderate', 'vigorous'])
    for lvl in ('still', 'vigorous'): print(f'{name:8s} {lvl:8s}: {", ".join(t for t in med.sort_values().index if g[t] == lvl)}')
    return df.assign(block=df.task.map(g))
PR, MR = blocks(PR, 'PADS'), blocks(MR, 'MONIPAR')
def person(df, sessions=None):
    d = df if sessions is None else df[df.week.isin(sessions)]
    E0 = pd.concat([d.groupby('participant')[FEATS].mean().add_suffix('_mean'), d.groupby('participant')[FEATS].std().add_suffix('_std')], axis=1)
    S = d[d.block == 'still'].groupby('participant')[FEATS].mean().add_prefix('still__')
    V = d[d.block == 'vigorous'].groupby('participant')[FEATS].mean().add_prefix('vigorous__')
    return pd.concat([E0, S, V], axis=1)
XP = person(PR); XP = XP.loc[XP.index.intersection(YP.index)]; yP = YP.loc[XP.index].to_numpy()
XM = person(MR); yM = YM.loc[XM.index].to_numpy()
SETS = {'E0 all tasks mixed': [f'{f}_{s}' for f in FEATS for s in ('mean', 'std')],
        'TIM still+vigorous (primary)': [f'still__{f}' for f in FEATS] + [f'vigorous__{f}' for f in FEATS],
        'TIM4 still tremor features': [f'still__{f}' for f in TIM4]}

# =====================================================================================================
banner('STEP 4 · train on PADS (inner CV for C + threshold), test ONCE on Monipar')
# =====================================================================================================
def zfit(X):                                  # per-dataset standardisation from that dataset's own UNLABELLED rows
    med = X.median(); Xf = X.fillna(med); sd = Xf.std(ddof=0).replace(0, 1).fillna(1); return med, Xf.mean(), sd
def zapply(X, st): med, mu, sd = st; return ((X.fillna(med) - mu) / sd).to_numpy()
def youden(y, p):
    f, t, th = roc_curve(y, p); j = t - f; b = np.flatnonzero(j == j.max()); return float(np.clip(th[b[np.argmin(np.abs(th[b] - .5))]], 1e-6, 1 - 1e-6))
def fit_pads(cols, y=None, seed=SEED):
    y = yP if y is None else y; X = XP[cols]; w = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (y == 0).sum())); best = None
    for C in (0.01, 0.1, 1.0):
        oof = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            st = zfit(X.iloc[a]); m = LogisticRegression(C=C, max_iter=5000).fit(zapply(X.iloc[a], st), y[a], sample_weight=w[a])
            oof[b] = m.predict_proba(zapply(X.iloc[b], st))[:, 1]
        s_ = roc_auc_score(y, oof)
        if best is None or s_ > best[0]: best = (s_, C, youden(y, oof), oof)
    m = LogisticRegression(C=best[1], max_iter=5000).fit(zapply(X, zfit(X)), y, sample_weight=w)
    return m, best[2], best[0]
def score_monipar(m, cols, X=None):
    X = XM[cols] if X is None else X[cols]; return m.predict_proba(zapply(X, zfit(X)))[:, 1]
def mets(y, p, thr):
    pr = p >= thr; tp = int((pr & (y == 1)).sum()); fn = int((~pr & (y == 1)).sum()); tn = int((~pr & (y == 0)).sum()); fp = int((pr & (y == 0)).sum())
    se, sp = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return {'AUC': roc_auc_score(y, p), 'balanced_acc': (se + sp) / 2, 'sensitivity': se, 'specificity': sp, 'TP': tp, 'FN': fn, 'TN': tn, 'FP': fp}
def boot(y, p, ref=None):
    rng = np.random.default_rng(SEED); i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0); A, D = [], []
    for _ in range(N_BOOT):
        s_ = np.r_[rng.choice(i1, i1.size), rng.choice(i0, i0.size)]; A.append(roc_auc_score(y[s_], p[s_]))
        if ref is not None: D.append(A[-1] - roc_auc_score(y[s_], ref[s_]))
    return np.percentile(A, [2.5, 97.5]), (np.percentile(D, [2.5, 97.5]) if D else None)
def delong(y, s1, s2):
    pos, neg = y == 1, y == 0
    def c(s):
        X_, Y_ = s[pos], s[neg]; V = (X_[:, None] > Y_[None]) + .5 * (X_[:, None] == Y_[None]); return V.mean(), V.mean(1), V.mean(0)
    a1, v10, v01 = c(s1); a2, w10, w01 = c(s2)
    S_ = np.cov(np.vstack([v10, w10])) / pos.sum() + np.cov(np.vstack([v01, w01])) / neg.sum()
    var = S_[0, 0] + S_[1, 1] - 2 * S_[0, 1]; return 2 * (1 - norm.cdf(abs((a1 - a2) / np.sqrt(var)))) if var > 0 else 1.0
RES, P, MODELS = [], {}, {}
for name, cols in SETS.items():
    m, thr, pads_cv = fit_pads(cols); p = score_monipar(m, cols); P[name] = p; MODELS[name] = (m, thr)
    RES.append({'model': name, 'PADS_inner_CV_AUC': pads_cv, **mets(yM, p, thr)})
ref = P['E0 all tasks mixed']
for r in RES:
    (lo, hi), d = boot(yM, P[r['model']], None if r['model'].startswith('E0') else ref)
    r['AUC_95CI'] = f'{lo:.3f}-{hi:.3f}'; r['CI_above_0.5'] = lo > 0.5
    r['dAUC_vs_E0_95CI'] = '-' if d is None else f'{d[0]:+.3f} to {d[1]:+.3f}'
    r['DeLong_p_vs_E0'] = np.nan if r['model'].startswith('E0') else delong(yM, P[r['model']], ref)
RES = pd.DataFrame(RES); RES.to_csv(f'{OUT}/tables/RESULTS_PADS_to_MONIPAR.csv', index=False)
pd.set_option('display.width', 250)
print(RES[['model', 'PADS_inner_CV_AUC', 'AUC', 'AUC_95CI', 'CI_above_0.5', 'dAUC_vs_E0_95CI', 'DeLong_p_vs_E0',
           'balanced_acc', 'sensitivity', 'specificity', 'TP', 'FN', 'TN', 'FP']].round(3).to_string(index=False))
pr = RES[RES.model == 'TIM still+vigorous (primary)'].iloc[0]; e0 = RES[RES.model == 'E0 all tasks mixed'].iloc[0]
PASS = bool(pr['CI_above_0.5'] and pr.AUC > e0.AUC)
print(f'\nPRIMARY ENDPOINT: TIM AUC {pr.AUC:.3f} [{pr.AUC_95CI}] vs E0 {e0.AUC:.3f} -> {"MET" if PASS else "NOT MET"}')

# =====================================================================================================
banner(f'STEP 5 · controls and sensitivity analyses')
# =====================================================================================================
cols = SETS['TIM still+vigorous (primary)']; sh = []
for i in range(N_SHUFFLE):
    m, _, _ = fit_pads(cols, y=np.random.default_rng(SEED + i).permutation(yP), seed=SEED + i); sh.append(roc_auc_score(yM, score_monipar(m, cols)))
sh = np.array(sh); p_perm = (1 + (sh >= pr.AUC).sum()) / (1 + len(sh))
print(f'shuffled PADS labels x{N_SHUFFLE}: mean AUC {sh.mean():.3f} (95% {np.percentile(sh, 2.5):.3f}-{np.percentile(sh, 97.5):.3f}) · permutation p = {p_perm:.3f}')
SENS = []
sup = XM.index.str.contains('supervised');
for name, c in SETS.items():
    m, thr = MODELS[name]
    SENS.append({'analysis': 'supervised PD vs healthy only', 'model': name, 'n': int(sup.sum()), 'AUC': roc_auc_score(yM[sup], score_monipar(m, c, XM[sup]))})
    X1 = person(MR, sessions=[1]); y1 = YM.loc[X1.index].to_numpy()
    SENS.append({'analysis': 'first session only', 'model': name, 'n': len(y1), 'AUC': roc_auc_score(y1, score_monipar(m, c, X1))})
SENS = pd.DataFrame(SENS); print(SENS.round(3).to_string(index=False)); SENS.to_csv(f'{OUT}/tables/SENSITIVITY.csv', index=False)

# ---- does each still-task feature point the same way in PADS and Monipar? (effect size d)
def d_(x, y):
    a, b = x[y == 1], x[y == 0]; s = np.sqrt(((len(a) - 1) * np.nanvar(a, ddof=1) + (len(b) - 1) * np.nanvar(b, ddof=1)) / (len(a) + len(b) - 2))
    return (np.nanmean(a) - np.nanmean(b)) / s if s > 0 else np.nan
EFF = pd.DataFrame({blk: {f: (d_(XP[f'{blk}__{f}'].to_numpy(), yP), d_(XM[f'{blk}__{f}'].to_numpy(), yM)) for f in FEATS} for blk in ('still', 'vigorous')})
rows_ = []
for blk in EFF:
    for f, (a, b) in EFF[blk].items(): rows_.append({'block': blk, 'feature': f, 'd_PADS': a, 'd_MONIPAR': b, 'same_direction': np.sign(a) == np.sign(b)})
EFF = pd.DataFrame(rows_); EFF.to_csv(f'{OUT}/tables/EFFECT_DIRECTIONS.csv', index=False)
print('\nsame PD direction in PADS and Monipar:', EFF.groupby('block').same_direction.mean().round(2).to_dict())

# =====================================================================================================
banner('STEP 6 · figure + summary')
# =====================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
for i, r in RES.iterrows():
    lo, hi = map(float, r.AUC_95CI.split('-')); c = '#EE6352' if 'primary' in r.model else ('#18938F' if 'TIM4' in r.model else '#7D879B')
    ax[0].errorbar(r.AUC, i, xerr=[[r.AUC - lo], [hi - r.AUC]], fmt='o', ms=10, color=c, capsize=6, lw=2.5)
ax[0].axvline(0.5, ls='--', color='k'); ax[0].set_yticks(range(len(RES))); ax[0].set_yticklabels(RES.model); ax[0].invert_yaxis()
ax[0].set_xlabel('AUC on Monipar (trained on PADS only)'); ax[0].set_title('Third cohort: never used to build the method')
for blk, c in (('still', '#18938F'), ('vigorous', '#EE6352')):
    e = EFF[EFF.block == blk]; ax[1].scatter(e.d_PADS, e.d_MONIPAR, s=80, color=c, label=f'{blk} tasks ({e.same_direction.mean():.0%} same direction)')
ax[1].axhline(0, color='k', lw=.8); ax[1].axvline(0, color='k', lw=.8); ax[1].set_xlabel('effect size in PADS (+ = higher in PD)')
ax[1].set_ylabel('effect size in Monipar'); ax[1].legend(); ax[1].set_title('Does each feature point the same way?')
plt.tight_layout(); plt.savefig(f'{OUT}/figures/third_cohort.png', dpi=200); plt.show()
json.dump({'prereg_sha256': PREREG['sha256'], 'primary_met': PASS, 'results': RES.to_dict('records'),
           'shuffled_mean_auc': float(sh.mean()), 'permutation_p': float(p_perm), 'sensitivity': SENS.to_dict('records'),
           'effect_direction_agreement': EFF.groupby('block').same_direction.mean().to_dict(),
           'cite_monipar': 'Sigcha et al., Front. Neurol. 2023;14:1326640 (data CC BY 4.0, Zenodo 8104853)'},
          open(f'{OUT}/SUMMARY.json', 'w'), indent=1, default=str)
banner(f'DONE · screenshot STEP 4, STEP 5 and the figure · saved in {OUT}')

P_MONIPAR = {k: np.asarray(v) for k, v in P.items()}; Y_MONIPAR = np.asarray(yM)
print('\n>>> Part 1 done (Monipar). Starting Part 2 (BioStamp)...')


# #####################################################################################
# PART 2 of 3 · PD-BioStampRC21 (fourth cohort)
# #####################################################################################
# =====================================================================================
# NeuroSense · 4th cohort: PD-BioStampRC21 (17 PD + 17 healthy, forearm accelerometer, ~31 Hz)
# Paste into ONE Colab cell (CPU). ~5–10 min first time (PADS features are cached after).
# Train on PADS ONLY (355 people) → test ONCE on BioStamp. Watch only (no questionnaire here).
# Same idea as the Monipar test; pre-registration JSON (sha256) is written BEFORE BioStamp
# predictions are made. New output folder; nothing overwritten. Fixed seeds.
# Harmonisation (needed because BioStamp records at ~31 Hz): every signal → accelerometer
# magnitude → resampled to 30 Hz → band-pass 0.3–12 Hz → 10 features. Tremor band 3.5–7.5 Hz.
# =====================================================================================
import os, re, glob, json, time, hashlib, warnings, io
warnings.filterwarnings('ignore')
from google.colab import drive
if not os.path.exists('/content/drive/MyDrive'): drive.mount('/content/drive')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, welch
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, confusion_matrix
from joblib import Parallel, delayed

SEED = 42; rng = np.random.RandomState(SEED)
DR = '/content/drive/MyDrive'; ROOT = f'{DR}/NeuroSense'; RAW = f'{ROOT}/raw_data'
BASE = f'{DR}/NeuroSense_BIOCLITE_Validation'
OUT = f'{BASE}/27_BioStamp4th_{time.strftime("%Y%m%d_%H%M%S")}'
os.makedirs(OUT + '/tables', exist_ok=True); os.makedirs(OUT + '/figures', exist_ok=True)
FS = 30.0; LO, HI = 0.3, 12.0
print('Output folder:', OUT)

# ---------- BioStamp labels (from Clinic_DataPDBioStampRCStudy.csv, IEEE DataPort, CC BY 4.0) ----------
CLINIC = open(os.environ.get('NS_BIOSTAMP_CLINIC', f'{BASE}/biostamp_clinic.csv')).read()  # clinical table from PD-BioStampRC21 (IEEE DataPort); not redistributed here
CL = pd.read_csv(io.StringIO(CLINIC), dtype={'ID': str}).set_index('ID')
arm = CL[['a', 'b', 'a_off', 'b_off', 'a_on', 'b_on']].max(axis=1)   # rest tremor, upper limbs (3.17a/b)
CL['arm_tremor'] = (arm.fillna(0) > 0).astype(int)

# ---------- signal → 10 features ----------
bb, aa = butter(4, [LO / (FS / 2), HI / (FS / 2)], btype='band')
NAMES = ['mav', 'std', 'rms', 'range', 'p95', 'domfreq', 'logpow', 'tremshare', 'specent', 'logjerk']
def to30(t_s, mag):
    """resample an irregular/any-rate signal to a uniform 30 Hz grid (with anti-alias low-pass if needed)."""
    t_s = np.asarray(t_s, float); mag = np.asarray(mag, float)
    ok = np.isfinite(t_s) & np.isfinite(mag); t_s, mag = t_s[ok], mag[ok]
    if len(t_s) < 20: return None
    o = np.argsort(t_s); t_s, mag = t_s[o], mag[o]
    fs_in = 1.0 / np.median(np.diff(t_s)) if np.median(np.diff(t_s)) > 0 else FS
    if fs_in > 2 * HI + 2:                                  # anti-alias before downsampling
        b2, a2 = butter(4, HI / (fs_in / 2), btype='low'); mag = filtfilt(b2, a2, mag)
    grid = np.arange(t_s[0], t_s[-1], 1.0 / FS)
    return np.interp(grid, t_s, mag) if len(grid) >= 20 else None
def feats(sig):
    if sig is None or len(sig) < int(4 * FS): return [np.nan] * 10
    x = filtfilt(bb, aa, sig - np.mean(sig))
    fr, pw = welch(x, fs=FS, nperseg=min(256, len(x))); band = (fr >= LO) & (fr <= HI)
    pw, fr = pw[band], fr[band]; tot = pw.sum() + 1e-12; p = pw / tot
    return [np.mean(np.abs(x)), x.std(), np.sqrt(np.mean(x ** 2)), np.ptp(x), np.percentile(np.abs(x), 95),
            fr[np.argmax(pw)], np.log(tot), pw[(fr >= 3.5) & (fr <= 7.5)].sum() / tot,
            -(p * np.log(p + 1e-12)).sum() / np.log(len(p)), np.log(np.mean(np.abs(np.diff(x))) * FS + 1e-9)]

# ---------- PADS: labels + per-task features (cached) ----------
def pid_of(v):
    s = re.sub(r'\D', '', str(v)); return int(s) if s else None
pat = {}
for f in glob.glob(ROOT + '/**/*.json', recursive=True):
    try: d = json.load(open(f))
    except Exception: continue
    if isinstance(d, dict) and 'condition' in d and 'item' not in d:
        p = pid_of(d.get('id', d.get('subject_id', os.path.basename(f))))
        if p is not None: pat[p] = str(d['condition']).strip().lower()
PADS_Y = {p: (1 if c in ("parkinson's", 'parkinsons', "parkinson's disease") else 0) for p, c in pat.items()
          if c.startswith('healthy') or c in ("parkinson's", 'parkinsons', "parkinson's disease")}
CACHE = sorted(glob.glob(BASE + '/*/tables/PADS_acc30_task_features_v1.csv'))
if CACHE:
    PT = pd.read_csv(CACHE[-1]); print('Loaded PADS 30 Hz feature cache:', CACHE[-1])
else:
    FILE_RE = re.compile(r'(\d{3})_(.+)_(Left|Right)Wrist\.txt$')
    files = [f for f in glob.glob(RAW + '/**/movement/timeseries/*.txt', recursive=True)
             if FILE_RE.search(os.path.basename(f)) and int(FILE_RE.search(os.path.basename(f)).group(1)) in PADS_Y]
    def one(f):
        pid, task, side = FILE_RE.search(os.path.basename(f)).groups()
        try: a = np.loadtxt(f, delimiter=',')
        except Exception:
            try: a = np.loadtxt(f)
            except Exception: return None
        if a.ndim != 2 or a.shape[1] < 4: return None
        c0 = 1 if a.shape[1] in (4, 7) else 0
        t = a[:, 0] if c0 == 1 else np.arange(len(a)) / 100.0
        mag = np.linalg.norm(a[:, c0:c0 + 3], axis=1)
        return dict(zip(['pid', 'task', 'side'] + NAMES, [int(pid), task, side] + feats(to30(t, mag))))
    t0 = time.time(); res = Parallel(n_jobs=8, prefer='threads')(delayed(one)(f) for f in files)
    PT = pd.DataFrame([r for r in res if r]); PT.to_csv(OUT + '/tables/PADS_acc30_task_features_v1.csv', index=False)
    print(f'PADS: {len(PT)} recordings → features in {time.time()-t0:.0f}s')
PT = PT.groupby(['pid', 'task'])[NAMES].mean().reset_index()          # average the two wrists

# ---------- BioStamp: load extracted forearm data + annotations ----------
def find(name):
    hits = glob.glob(f'{DR}/**/{name}', recursive=True)
    if not hits: raise FileNotFoundError(f'{name} not found anywhere in My Drive')
    return sorted(hits)[0]
SIG = pd.read_csv(find('biostamp_forearm_tasks.csv.gz'), dtype={'pid': str})
ANN = pd.read_csv(find('biostamp_annotations.csv'), dtype=str)
SIG['pid'] = SIG['pid'].str.zfill(3); ANN['pid'] = ANN['pid'].str.zfill(3)
low = {c: c.lower() for c in ANN.columns}
cs = next(c for c in ANN.columns if 'start' in low[c]); ce = next(c for c in ANN.columns if 'stop' in low[c] or 'end' in low[c])
text_cols = [c for c in ANN.columns if c not in ('pid', cs, ce) and 'id' not in low[c].replace('pid', '')]
print('\nAnnotation columns:', list(ANN.columns), '| task label built from:', text_cols)
def clean(row):
    s = ' | '.join(str(row[c]) for c in text_cols if pd.notna(row[c]) and str(row[c]).strip())
    s = re.sub(r'\b(ON|OFF|On|Off|on|off)\b', '', s)                # medication words must not define a task
    return re.sub(r'[\s,|]+$', '', re.sub(r'\s+', ' ', s)).strip(' ,|')
ANN['label'] = ANN.apply(clean, axis=1)
ANN['med_on'] = ANN[text_cols].astype(str).apply(lambda r: bool(re.search(r'\bON\b', ' '.join(r), re.I)), axis=1)
ANN['s'] = pd.to_numeric(ANN[cs], errors='coerce'); ANN['e'] = pd.to_numeric(ANN[ce], errors='coerce')
ANN = ANN[(ANN.e - ANN.s >= 5000) & (ANN.e - ANN.s <= 600000) & ANN.pid.isin(CL.index)]
print('\nMost common annotated tasks (label → number of windows):')
print(ANN.label.value_counts().head(30).to_string())

def biostamp_windows(exclude_on=False):
    rows = []
    for pid, g in SIG.groupby('pid'):
        a = ANN[ANN.pid == pid]
        if exclude_on and CL.loc[pid, 'Status'] == 'PD': a = a[~a.med_on]
        for side, gs in g.groupby('side'):
            t = gs.t_ms.values; mag = np.sqrt(gs.x_g.values ** 2 + gs.y_g.values ** 2 + gs.z_g.values ** 2)
            for _, r in a.iterrows():
                m = (t >= r.s) & (t <= r.e)
                if m.sum() < 5 * 25: continue
                rows.append(dict(zip(['pid', 'label', 'side'] + NAMES, [pid, r.label, side] + feats(to30(t[m] / 1000.0, mag[m])))))
    W = pd.DataFrame(rows)
    return W.groupby(['pid', 'label'])[NAMES].mean().reset_index()     # average windows + both forearms
BT = biostamp_windows()
# keep tasks done by ≥50% of BOTH groups (so a task can't stand in for the diagnosis)
st = CL['Status']
cov = BT.assign(g=BT.pid.map(st)).groupby(['label', 'g']).pid.nunique().unstack(fill_value=0)
keep = cov[(cov.get('PD', 0) >= 0.5 * (st == 'PD').sum()) & (cov.get('Control', 0) >= 0.5 * (st == 'Control').sum())].index
BT = BT[BT.label.isin(keep)]
print(f'\nBioStamp: {BT.pid.nunique()} people · {len(keep)} tasks kept (done by ≥50% of PD and of healthy)')

# ---------- TIM (label-free): rank tasks by median movement (std), thirds ----------
def tim_blocks(T, key):
    inten = T.groupby(key)['std'].median().sort_values(); n = len(inten); k = max(1, n // 3)
    return list(inten.index[:k]), list(inten.index[-k:]), inten
def build(T, key, still, vig):
    allf = T.groupby('pid')[NAMES].mean().add_prefix('all_')
    s = T[T[key].isin(still)].groupby('pid')[NAMES].mean().add_prefix('still_')
    v = T[T[key].isin(vig)].groupby('pid')[NAMES].mean().add_prefix('vig_')
    return pd.concat([allf, s, v], axis=1)
p_still, p_vig, p_int = tim_blocks(PT, 'task'); b_still, b_vig, b_int = tim_blocks(BT, 'label')
print('\nPADS   still:', p_still, '\n       vigorous:', p_vig)
print('BioStamp still:', b_still, '\n         vigorous:', b_vig)
XP = build(PT, 'task', p_still, p_vig); XP = XP.loc[[p for p in XP.index if p in PADS_Y]]
yP = np.array([PADS_Y[p] for p in XP.index])
XB = build(BT, 'label', b_still, b_vig); yB = (CL.loc[XB.index, 'Status'] == 'PD').astype(int).values
def zs(X):  # label-free per-dataset standardisation (unsupervised domain alignment, no labels used)
    return (X - X.median()) / (X.std() + 1e-9)
SETS = {'E0_all_tasks_mixed': [f'all_{n}' for n in NAMES],
        'TIM_still+vigorous (PRIMARY)': [f'still_{n}' for n in NAMES] + [f'vig_{n}' for n in NAMES],
        'TIM_still_4_tremor': [f'still_{n}' for n in ('tremshare', 'specent', 'logjerk', 'domfreq')]}
def model(): return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                  LogisticRegression(C=0.1, class_weight='balanced', max_iter=5000))

# ---------- PRE-REGISTRATION (written before any BioStamp prediction) ----------
prereg = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), train='PADS PD vs healthy, all 355, accelerometer only',
              test='PD-BioStampRC21, 17 PD + 17 healthy, forearm accelerometer, tested once',
              harmonisation='magnitude → 30 Hz → band-pass 0.3–12 Hz → 10 features; per-dataset label-free z-scoring',
              tim='tasks ranked by median std within each dataset, bottom/top third (no labels)',
              model='standardised L2 logistic regression C=0.1, class-balanced', primary_endpoint=
              'AUC(TIM) > AUC(E0) on BioStamp, one-sided DeLong p < 0.05, AND TIM AUC 95% bootstrap CI lower bound > 0.5',
              secondary='threshold from PADS inner CV (max balanced acc); TIM_still_4_tremor; 200-label-shuffle control; '
                        'tremor vs no-tremor PD subgroups; excluding ON-medication windows',
              pads_still=p_still, pads_vig=p_vig, bio_still=b_still, bio_vig=b_vig, seed=SEED)
s = json.dumps(prereg, indent=1, sort_keys=True); h = hashlib.sha256(s.encode()).hexdigest()
open(OUT + '/PREREGISTRATION.json', 'w').write(s); open(OUT + '/PREREGISTRATION.sha256', 'w').write(h)
print('\nPre-registration saved · sha256', h[:16], '…')

# ---------- stats helpers ----------
def _mid(x):
    J = np.argsort(x, kind='mergesort'); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]: j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1; i = j
    out = np.empty(N); out[J] = T; return out
def delong(y, a, b):
    o = np.argsort(-y, kind='mergesort'); m = int(y.sum()); n = len(y) - m
    P = np.vstack([a, b])[:, o]; tx = np.array([_mid(r[:m]) for r in P]); ty = np.array([_mid(r[m:]) for r in P])
    tz = np.array([_mid(r) for r in P]); auc = tz[:, :m].sum(1) / m / n - (m + 1) / 2 / n
    v01 = (tz[:, :m] - tx) / n; v10 = 1 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n; var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (auc[0] - auc[1]) / np.sqrt(var); return auc, z, norm.sf(z)
def boot_ci(y, p, B=2000):
    r = np.random.RandomState(SEED); v = []
    for _ in range(B):
        i = r.randint(0, len(y), len(y))
        if 0 < y[i].sum() < len(i): v.append(roc_auc_score(y[i], p[i]))
    return np.percentile(v, [2.5, 97.5])
def thr_bal(y, p):
    best, bt = -1, .5
    for t in np.unique(np.round(p, 4)):
        se = ((p >= t) & (y == 1)).sum() / max(y.sum(), 1); sp = ((p < t) & (y == 0)).sum() / max((y == 0).sum(), 1)
        if (se + sp) / 2 > best: best, bt = (se + sp) / 2, t
    return bt

# ---------- train on PADS, test once on BioStamp ----------
XPz, XBz = zs(XP), zs(XB); R, PRED = [], {}
for name, cols in SETS.items():
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(model(), XPz[cols], yP, cv=cv, method='predict_proba')[:, 1]
    t = thr_bal(yP, oof); m = model().fit(XPz[cols], yP); pb = m.predict_proba(XBz[cols])[:, 1]; PRED[name] = pb
    tn, fp, fn, tp = confusion_matrix(yB, (pb >= t).astype(int), labels=[0, 1]).ravel()
    lo, hi = boot_ci(yB, pb); se, sp = tp / (tp + fn), tn / (tn + fp)
    R.append(dict(features=name, PADS_cv_AUC=round(roc_auc_score(yP, oof), 3), BioStamp_AUC=round(roc_auc_score(yB, pb), 3),
                  CI95=f'{lo:.3f}–{hi:.3f}', TN=tn, FP=fp, FN=fn, TP=tp, accuracy=round((tp + tn) / len(yB), 3),
                  sensitivity=round(se, 3), specificity=round(sp, 3), balanced=round((se + sp) / 2, 3)))
RES = pd.DataFrame(R); RES.to_csv(OUT + '/tables/RESULTS_biostamp.csv', index=False)
auc, z, p1 = delong(yB, PRED['TIM_still+vigorous (PRIMARY)'], PRED['E0_all_tasks_mixed'])
# shuffle control: retrain on PADS with shuffled labels 200×
cols = SETS['TIM_still+vigorous (PRIMARY)']; null = []
for i in range(200):
    ys = rng.permutation(yP); null.append(roc_auc_score(yB, model().fit(XPz[cols], ys).predict_proba(XBz[cols])[:, 1]))
null = np.array(null); p_perm = (1 + (null >= auc[0]).sum()) / 201
# direction agreement (still block): sign of PD − healthy standardised difference, PADS vs BioStamp
def eff(X, y, c): return (X.loc[y == 1, c].mean() - X.loc[y == 0, c].mean()) / (X[c].std() + 1e-9)
agree = {blk: np.mean([np.sign(eff(XP, yP, f'{blk}_{n}')) == np.sign(eff(XB, yB, f'{blk}_{n}')) for n in NAMES]) for blk in ('still', 'vig', 'all')}
# subgroups: PD with vs without visible arm rest tremor (each vs all healthy)
pb = PRED['TIM_still+vigorous (PRIMARY)']; trem = CL.loc[XB.index, 'arm_tremor'].values
sub = {}
for lab, mask in (('PD with arm rest tremor', (yB == 0) | ((yB == 1) & (trem == 1))), ('PD without visible tremor', (yB == 0) | ((yB == 1) & (trem == 0)))):
    if 0 < yB[mask].sum() < mask.sum(): sub[lab] = (int(yB[mask].sum()), round(roc_auc_score(yB[mask], pb[mask]), 3))
# sensitivity: drop ON-medication windows for PD
try:
    BT2 = biostamp_windows(exclude_on=True); BT2 = BT2[BT2.label.isin(keep)]
    XB2 = zs(build(BT2, 'label', b_still, b_vig)); yB2 = (CL.loc[XB2.index, 'Status'] == 'PD').astype(int).values
    auc_off = roc_auc_score(yB2, model().fit(XPz[cols], yP).predict_proba(XB2[cols])[:, 1])
except Exception as e:
    auc_off = None

# ---------- figure ----------
plt.figure(figsize=(7, 3.6))
plt.hist(null, bins=25, color='#C9CDD8', label='200 shuffled-label models'); plt.axvline(auc[0], color='#EE6352', lw=3, label=f'TIM real = {auc[0]:.3f}')
plt.axvline(auc[1], color='#7D879B', lw=2, ls='--', label=f'all tasks mixed = {auc[1]:.3f}'); plt.xlabel('AUC on BioStamp'); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT + '/figures/biostamp_shuffle.png', dpi=200); plt.close()

# ---------- summary ----------
met = (auc[0] > auc[1]) and (p1 < 0.05) and (float(RES.iloc[1]['CI95'].split('–')[0]) > 0.5)
summ = dict(n_people=len(yB), n_PD=int(yB.sum()), AUC_TIM=round(auc[0], 3), AUC_E0=round(auc[1], 3), delong_one_sided_p=round(p1, 4),
            shuffle_mean=round(null.mean(), 3), permutation_p=round(p_perm, 4), direction_agreement=agree, subgroups=sub,
            AUC_TIM_excluding_ON_windows=None if auc_off is None else round(auc_off, 3), primary_endpoint_met=bool(met), prereg_sha256=h)
json.dump(summ, open(OUT + '/SUMMARY.json', 'w'), indent=1, default=float)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print('\n' + '=' * 78 + '\nSUMMARY · trained on PADS only, tested once on PD-BioStampRC21 (forearm, ~31 Hz)\n' + '=' * 78)
print(RES.to_string(index=False))
print(f"\nPrimary: TIM AUC {auc[0]:.3f} vs all-tasks-mixed {auc[1]:.3f} · DeLong one-sided p = {p1:.4f}")
print(f"Shuffle control: mean AUC {null.mean():.3f} · permutation p = {p_perm:.4f}")
print('Same PD direction PADS vs BioStamp:', {k: f'{v:.0%}' for k, v in agree.items()})
print('Subgroups (n PD, AUC):', sub)
print('TIM AUC excluding ON-medication windows:', None if auc_off is None else round(auc_off, 3))
print('\nPRIMARY ENDPOINT MET' if met else '\nPrimary endpoint NOT met (report honestly)')
print('Saved to', OUT, '\n→ Screenshot from "Annotation columns" down AND the SUMMARY,.')

print('\n>>> Part 2 done (BioStamp). Starting Part 3 (ROC curves)...')




# #####################################################################################
# PART 4 · POST-HOC sensitivity: number of intensity blocks K = 2..5
# #####################################################################################
import numpy as np, pandas as pd, os, time, json
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
SENS = f'{BASE}/30_BlockSensitivity_{time.strftime("%Y%m%d_%H%M%S")}'; os.makedirs(SENS, exist_ok=True)
print('\n' + '=' * 100 + '\nPART 4 · POST-HOC: number of task blocks (K) · saved to ' + SENS + '\n' + '=' * 100)

def boot_auc(y, p, B=2000, seed=42):
    r = np.random.RandomState(seed); v = []
    for _ in range(B):
        i = r.randint(0, len(y), len(y))
        if 0 < y[i].sum() < len(i): v.append(roc_auc_score(y[i], p[i]))
    return np.percentile(v, [2.5, 97.5])

# ---------- Monipar: same features, same model code as Part 1 (fit_pads logic), K blocks via qcut on task rank
def mon_blocks(df, K):
    med = df.groupby('task').acc_std.median(); g = pd.qcut(med.rank(method='first'), K, labels=False)
    lo = [t for t in med.index if g[t] == 0]; hi = [t for t in med.index if g[t] == K - 1]
    S = df[df.task.isin(lo)].groupby('participant')[FEATS].mean().add_prefix('lo__')
    V = df[df.task.isin(hi)].groupby('participant')[FEATS].mean().add_prefix('hi__')
    return pd.concat([S, V], axis=1), lo, hi
def mon_fit_score(Xtr, ytr, Xte):
    w = np.where(ytr == 1, len(ytr) / (2 * ytr.sum()), len(ytr) / (2 * (ytr == 0).sum())); best = None
    for C in (0.01, 0.1, 1.0):
        oof = np.zeros(len(ytr))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xtr, ytr):
            st = zfit(Xtr.iloc[a]); m = LogisticRegression(C=C, max_iter=5000).fit(zapply(Xtr.iloc[a], st), ytr[a], sample_weight=w[a])
            oof[b] = m.predict_proba(zapply(Xtr.iloc[b], st))[:, 1]
        s_ = roc_auc_score(ytr, oof)
        if best is None or s_ > best[0]: best = (s_, C)
    m = LogisticRegression(C=best[1], max_iter=5000).fit(zapply(Xtr, zfit(Xtr)), ytr, sample_weight=w)
    return m.predict_proba(zapply(Xte, zfit(Xte)))[:, 1]
PRm = PR[PR.participant.isin(YP.index)]
rows = []
e0_cols = [f'{f}_{s}' for f in FEATS for s in ('mean', 'std')]
def e0(df):
    return pd.concat([df.groupby('participant')[FEATS].mean().add_suffix('_mean'), df.groupby('participant')[FEATS].std().add_suffix('_std')], axis=1)
XPe, XMe = e0(PRm), e0(MR); yPe = YP.loc[XPe.index].to_numpy(); yMe = YM.loc[XMe.index].to_numpy()
p_e0_m = mon_fit_score(XPe[e0_cols], yPe, XMe[e0_cols]); a_e0_m = roc_auc_score(yMe, p_e0_m)
for K in (2, 3, 4, 5):
    try:
        XPk, plo, phi = mon_blocks(PRm, K); XMk, mlo, mhi = mon_blocks(MR, K)
        XPk = XPk.dropna(how='all'); XMk = XMk.loc[XMe.index]
        p = mon_fit_score(XPk, YP.loc[XPk.index].to_numpy(), XMk); a = roc_auc_score(yMe, p); lo, hi = boot_auc(yMe, p)
        _, _, pd1 = delong(yMe, p, p_e0_m)
        rows.append(dict(cohort='Monipar', K=K, tasks_per_end_PADS=f'{len(plo)}/{len(phi)}', tasks_per_end_ext=f'{len(mlo)}/{len(mhi)}',
                         AUC=round(a, 3), CI95=f'{lo:.3f}-{hi:.3f}', E0_AUC=round(a_e0_m, 3), DeLong_one_sided_p=round(float(pd1), 4)))
    except Exception as e:
        rows.append(dict(cohort='Monipar', K=K, note=f'failed: {e}'))

# ---------- BioStamp: same features, same model() and zs() as Part 2, K blocks = n//K tasks at each end
def bio_blocks(T, key, K):
    inten = T.groupby(key)['std'].median().sort_values(); k = max(1, len(inten) // K)
    return list(inten.index[:k]), list(inten.index[-k:])
p_e0_b = model().fit(XPz[SETS['E0_all_tasks_mixed']], yP).predict_proba(XBz[SETS['E0_all_tasks_mixed']])[:, 1]; a_e0_b = roc_auc_score(yB, p_e0_b)
for K in (2, 3, 4, 5):
    try:
        ps, pv = bio_blocks(PT, 'task', K); bs, bv = bio_blocks(BT, 'label', K)
        XPk = build(PT, 'task', ps, pv); XPk = XPk.loc[[q for q in XPk.index if q in PADS_Y]]; yPk = np.array([PADS_Y[q] for q in XPk.index])
        XBk = build(BT, 'label', bs, bv).loc[XB.index]
        cols = [f'still_{n}' for n in NAMES] + [f'vig_{n}' for n in NAMES]
        p = model().fit(zs(XPk)[cols], yPk).predict_proba(zs(XBk)[cols])[:, 1]; a = roc_auc_score(yB, p); lo, hi = boot_auc(yB, p)
        _, _, pd1 = delong(yB, p, p_e0_b)
        rows.append(dict(cohort='PD-BioStampRC21', K=K, tasks_per_end_PADS=f'{len(ps)}/{len(pv)}', tasks_per_end_ext=f'{len(bs)}/{len(bv)}',
                         AUC=round(a, 3), CI95=f'{lo:.3f}-{hi:.3f}', E0_AUC=round(a_e0_b, 3), DeLong_one_sided_p=round(float(pd1), 4)))
    except Exception as e:
        rows.append(dict(cohort='PD-BioStampRC21', K=K, note=f'failed: {e}'))

SR = pd.DataFrame(rows); SR.to_csv(SENS + '/BLOCK_SENSITIVITY.csv', index=False)
pd.set_option('display.width', 200)
print('\nPOST-HOC · TIM with K intensity blocks (stillest + most vigorous block). K = 3 is the pre-specified analysis.\n')
for _, r in SR.iterrows():
    if 'note' in r and isinstance(r.get('note'), str): print(f"{r.cohort:16s} K={r.K}: {r.note}"); continue
    print(f"{r.cohort:16s} K={int(r.K)} | tasks per end PADS {r.tasks_per_end_PADS}, external {r.tasks_per_end_ext} | "
          f"AUC {r.AUC:.3f} ({r.CI95}) | E0 {r.E0_AUC:.3f} | DeLong p {r.DeLong_one_sided_p}")
print('\nCheck: the K = 3 rows should match the original results (Monipar 0.918, BioStamp 0.720).')
print('Saved to', SENS, '\n-> Screenshot from "PART 4" down.')
