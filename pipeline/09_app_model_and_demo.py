# =====================================================================================================
# NeuroSense-Check v2 · THE ORIGINAL MODEL + DEMO APP · ONE COLAB CELL (CPU · ~5 min, or ~15 min the first time)
# -----------------------------------------------------------------------------------------------------
# The model (what is new):
#   1. MOTION: accelerometer-only, still-task tremor features (task-intensity matching: tasks are grouped by how much
#      people move, WITHOUT labels, and only the stillest third is used). Works on almost any smartwatch, one wrist.
#   2. SYMPTOMS: the 30 yes/no non-motor questions (smell, sleep, constipation, ...). Needs no hardware.
#   3. COMBINED: a small meta-model trained only on inner cross-validated predictions of 1 and 2 (stacking).
#   Each part also works alone, so a person WITHOUT a watch can still be screened.
#
# Evaluation built in: person-level nested cross-validation on PADS (5 outer x 5 inner, 3 repeats), single-wrist scoring
# (what the app really sees), balanced accuracy + AUC. The numbers are shown inside the app.
# Then the app launches with a public link (…gradio.live) that works on any phone.
#
# RULES: participant-level folds · everything fitted inside training folds · writes NEW folder 24_CheckV2_<timestamp>/
# (app.py + model + requirements.txt, ready for Hugging Face Spaces) · research prototype, NOT a diagnosis.
# =====================================================================================================
import os, re, sys, glob, json, time, shutil, datetime, subprocess, warnings
from concurrent.futures import ThreadPoolExecutor
warnings.filterwarnings('ignore')
try:
    import gradio
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gradio'], check=True)
try:
    from google.colab import drive
    if not os.path.exists('/content/drive/MyDrive'): drive.mount('/content/drive')
except ImportError:
    pass
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

DRIVE = os.environ.get('NS_DRIVE', '/content/drive/MyDrive')
ROOT = f'{DRIVE}/NeuroSense_BIOCLITE_Validation'
SEED, REPEATS = 42, int(os.environ.get('NS_REPEATS', 3))
OUT = f'{ROOT}/24_CheckV2_{datetime.datetime.now():%Y%m%d_%H%M%S}'; os.makedirs(OUT, exist_ok=True)
def banner(t): print('\n' + '=' * 100 + '\n' + t + '\n' + '=' * 100)
print('writes', OUT)

# ---------------------------------------------------------------- shared feature code (also written into app.py)
FEATURE_SRC = r'''
import numpy as np
from scipy.signal import butter, filtfilt, periodogram
G, FS, TRIM, MIN_S = 9.80665, 50.0, 0.5, 4.0
FEATS = ['acc_mean', 'acc_std', 'acc_rms', 'acc_range', 'acc_p95', 'acc_dominant_freq', 'acc_log_power',
         'acc_tremor_share', 'acc_spectral_entropy', 'acc_log_jerk']
_trapz = getattr(np, 'trapezoid', None) or np.trapz
def acc_features(t, acc, unit):
    """t in seconds, acc N x 3 in 'g' or 'm/s2' -> dict of 10 features on a 50 Hz gravity-free signal, or None."""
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
    f['seconds'] = grid.size / FS; f['native_fs'] = fs
    return f

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
class Std:
    def fit(self, X): self.med = X.median(); Xf = X.fillna(self.med); self.mu = Xf.mean(); self.sd = Xf.std(ddof=0).replace(0, 1).fillna(1); return self
    def __call__(self, X): return ((X.fillna(self.med) - self.mu) / self.sd).to_numpy()
class Motion:
    """logistic regression on still-task accelerometer features, one row per wrist (C picked by inner grouped CV)"""
    def __init__(self, feats): self.feats = feats
    def fit(self, Wtr, ytr_rows, groups, seed):
        X = Wtr[self.feats]; best = None
        for C in (0.03, 0.1, 0.3, 1.0):
            oof = np.zeros(len(X))
            for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, ytr_rows, groups):
                st = Std().fit(X.iloc[a]); m = LogisticRegression(C=C, class_weight='balanced', max_iter=5000).fit(st(X.iloc[a]), ytr_rows[a])
                oof[b] = m.predict_proba(st(X.iloc[b]))[:, 1]
            s = roc_auc_score(ytr_rows, oof)
            if best is None or s > best[0]: best = (s, C)
        self.st = Std().fit(X); self.m = LogisticRegression(C=best[1], class_weight='balanced', max_iter=5000).fit(self.st(X), ytr_rows); return self
    def predict(self, Wte): return self.m.predict_proba(self.st(Wte[self.feats]))[:, 1]
'''
open(f'{OUT}/neurosense_features.py', 'w').write(FEATURE_SRC)
sys.modules.pop('neurosense_features', None); sys.path.insert(0, OUT); import neurosense_features as NF
FEATS = NF.FEATS

# =====================================================================================================
banner('STEP 1 · PADS data: labels, accelerometer features per recording, questionnaire')
# =====================================================================================================
lab = sorted(glob.glob(f'{DRIVE}/**/NeuroSense_Participant_Level_Dataset.csv', recursive=True))
if not lab: raise FileNotFoundError('NeuroSense_Participant_Level_Dataset.csv not found')
L = pd.read_csv(lab[0])
if 'target' not in L.columns: L['target'] = L['condition'].map({"Parkinson's": 1, 'Healthy': 0})
Y = L.set_index(L.participant.astype(int))['target'].astype(int)
TS = next(iter(glob.glob(f'{DRIVE}/NeuroSense/raw_data/**/movement/timeseries', recursive=True)), None)
if TS is None: raise FileNotFoundError('PADS .../movement/timeseries not found')
pat = re.compile(r'^(\d{3})_(.+)_(LeftWrist|RightWrist)\.txt$')
cache = sorted(glob.glob(f'{ROOT}/2[34]_*/tables/PADS_acc_features_v1.csv')) + sorted(glob.glob(f'{ROOT}/2[34]_*/PADS_acc_features_v1.csv'))
cache = [c for c in cache if not c.startswith(OUT)]
if cache:
    PR = pd.read_csv(cache[-1]); print('reusing PADS accelerometer features (read-only):', cache[-1])
else:
    files = [f for f in sorted(glob.glob(f'{TS}/*.txt')) if pat.match(os.path.basename(f)) and int(pat.match(os.path.basename(f)).group(1)) in Y.index]
    def one(fp):
        m = pat.match(os.path.basename(fp))
        try: d = pd.read_csv(fp, header=None).apply(pd.to_numeric, errors='coerce').dropna().to_numpy(float)
        except Exception: return None
        if d.shape[1] < 4: return None
        f = NF.acc_features(d[:, 0], d[:, 1:4], 'g')
        return None if f is None else {'participant': int(m.group(1)), 'task': m.group(2), 'wrist': m.group(3), **{k: f[k] for k in FEATS}}
    t0 = time.time(); print(f'reading {len(files)} PADS files (~10 min, first time only)…')
    with ThreadPoolExecutor(16) as ex: PR = pd.DataFrame([r for r in ex.map(one, files) if r])
    print(f'done in {time.time() - t0:.0f} s')
PR.to_csv(f'{OUT}/PADS_acc_features_v1.csv', index=False)
med = PR.groupby('task').acc_std.median(); grp = pd.qcut(med.rank(method='first'), 3, labels=['still', 'moderate', 'vigorous'])
STILL = [t for t in med.sort_values().index if grp[t] == 'still']
print('still tasks (stillest third, chosen without labels):', STILL)
W = PR[PR.task.isin(STILL)].groupby(['participant', 'wrist'])[FEATS].mean().reset_index()      # one row per wrist

def to01(v):
    if isinstance(v, bool): return int(v)
    if isinstance(v, (int, float)) and not pd.isna(v): return int(v > 0)
    s = str(v).strip().lower(); return 1 if s in ('true', 'yes', 'y', 'ja', '1') else 0 if s in ('false', 'no', 'n', 'nein', '0') else np.nan
def walk(o, found):
    if isinstance(o, dict):
        if 'answer' in o and ('link_id' in o or 'text' in o or 'question' in o):
            k = str(o.get('link_id', o.get('question', o.get('text')))); found[k] = (to01(o['answer']), str(o.get('text', o.get('question', k))))
        for v in o.values(): walk(v, found)
    elif isinstance(o, list):
        for v in o: walk(v, found)
def pid_of(j, f):
    for k in ('subject_id', 'id', 'participant'):
        if k in j and re.findall(r'\d+', str(j[k])): return int(re.findall(r'\d+', str(j[k]))[-1])
    return int(re.findall(r'\d+', os.path.basename(f))[-1])
QF = sorted(glob.glob(f'{DRIVE}/NeuroSense/raw_data/**/questionnaire/*.json', recursive=True))
if not QF: raise FileNotFoundError('PADS questionnaire files not found (…/raw_data/**/questionnaire/*.json)')
rows, QTEXT = {}, {}
for f in QF:
    try:
        j = json.load(open(f)); found = {}; walk(j, found)
        if found: rows[pid_of(j, f)] = {f'q_{k}': v[0] for k, v in found.items()}; QTEXT.update({f'q_{k}': v[1] for k, v in found.items()})
    except Exception:
        pass
if not rows: raise ValueError(f'could not read questionnaire answers; first file keys: {list(json.load(open(QF[0])).keys())}')
XQ = pd.DataFrame.from_dict(rows, orient='index').sort_index(axis=1).fillna(0)
QCOLS = list(XQ.columns)
IDS = np.array(sorted(set(Y.index) & set(W.participant) & set(XQ.index)))
y = Y.loc[IDS].to_numpy(); XQ = XQ.loc[IDS]; W = W[W.participant.isin(IDS)].reset_index(drop=True)
print(f'people: {len(IDS)} (PD {y.sum()}, healthy {(y == 0).sum()}) · wrists: {len(W)} · questions: {len(QCOLS)}')

# =====================================================================================================
banner(f'STEP 2 · nested cross-validation ({REPEATS} x 5 outer folds) · person level · single wrist + both wrists')
# =====================================================================================================
TIM4 = ['acc_tremor_share', 'acc_spectral_entropy', 'acc_log_jerk', 'acc_dominant_freq']
Std, Motion = NF.Std, NF.Motion
def quest_model(seed):
    return LogisticRegressionCV(Cs=[0.01, 0.03, 0.1, 0.3, 1, 3], cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                                scoring='roc_auc', class_weight='balanced', max_iter=5000)
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
def person_motion(model, Wsub, pids, one_wrist=False):
    p = pd.Series(model.predict(Wsub), index=Wsub.index); d = Wsub.assign(p=p)
    if one_wrist: d = d.sort_values('wrist').groupby('participant').head(1)
    return d.groupby('participant').p.mean().reindex(pids).to_numpy()
def bal_thr(yy, p):
    s = np.unique(p); cuts = np.r_[0.0, (s[:-1] + s[1:]) / 2, 1.0]
    ba = [(((p >= c) & (yy == 1)).sum() / max((yy == 1).sum(), 1) + ((p < c) & (yy == 0)).sum() / max((yy == 0).sum(), 1)) / 2 for c in cuts]
    b = np.flatnonzero(np.isclose(ba, max(ba))); return float(cuts[b[len(b) // 2]])
def mets(yy, p, thr):
    pr = p >= thr; se = (pr & (yy == 1)).sum() / max((yy == 1).sum(), 1); sp = (~pr & (yy == 0)).sum() / max((yy == 0).sum(), 1)
    return {'AUC': roc_auc_score(yy, p), 'balanced_acc': (se + sp) / 2, 'sensitivity': se, 'specificity': sp, 'accuracy': ((pr == (yy == 1))).mean()}
def train_all(pids_tr, seed, feats):
    """inner CV -> OOF motion + questionnaire probabilities -> meta-model and thresholds; then refit both on all training people"""
    ytr = Y.loc[pids_tr].to_numpy(); om = np.zeros(len(pids_tr)); oq = np.zeros(len(pids_tr))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(pids_tr, ytr):
        Wa = W[W.participant.isin(pids_tr[a])]; mm = Motion(feats).fit(Wa, Y.loc[Wa.participant].to_numpy(), Wa.participant.to_numpy(), seed)
        om[b] = person_motion(mm, W[W.participant.isin(pids_tr[b])], pids_tr[b])
        oq[b] = quest_model(seed).fit(XQ.loc[pids_tr[a]], ytr[a]).predict_proba(XQ.loc[pids_tr[b]])[:, 1]
    meta = LogisticRegression(class_weight='balanced', max_iter=5000).fit(np.c_[logit(om), logit(oq)], ytr)
    pc = meta.predict_proba(np.c_[logit(om), logit(oq)])[:, 1]
    Wt = W[W.participant.isin(pids_tr)]
    return {'motion': Motion(feats).fit(Wt, Y.loc[Wt.participant].to_numpy(), Wt.participant.to_numpy(), seed),
            'quest': quest_model(seed).fit(XQ.loc[pids_tr], ytr), 'meta': meta,
            'thr': {'motion': bal_thr(ytr, om), 'questionnaire': bal_thr(ytr, oq), 'combined': bal_thr(ytr, pc)},
            'oof': {'motion': om, 'questionnaire': oq, 'combined': pc, 'y': ytr}}
R = []; t0 = time.time()
for feats_name, feats in (('4 tremor features', TIM4), ('10 still-task features', FEATS)):
    for r in range(REPEATS):
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(IDS, y)):
            M_ = train_all(IDS[tr], SEED + r, feats); pte = IDS[te]; yte = y[te]; Wte = W[W.participant.isin(pte)]
            pq = M_['quest'].predict_proba(XQ.loc[pte])[:, 1]
            for wr, one in (('both wrists', False), ('one wrist', True)):
                pm = person_motion(M_['motion'], Wte, pte, one_wrist=one)
                pc = M_['meta'].predict_proba(np.c_[logit(pm), logit(pq)])[:, 1]
                for nm, p in (('motion', pm), ('combined', pc)):
                    R.append({'motion_features': feats_name, 'wrists': wr, 'model': nm, 'repeat': r + 1, 'fold': k + 1, **mets(yte, p, M_['thr'][nm])})
            R.append({'motion_features': feats_name, 'wrists': '-', 'model': 'questionnaire', 'repeat': r + 1, 'fold': k + 1, **mets(yte, pq, M_['thr']['questionnaire'])})
        print(f'  {feats_name}: repeat {r + 1}/{REPEATS} done ({time.time() - t0:.0f} s)')
R = pd.DataFrame(R); R.to_csv(f'{OUT}/nested_cv_results.csv', index=False)
SUM = R.groupby(['motion_features', 'model', 'wrists'])[['AUC', 'balanced_acc', 'sensitivity', 'specificity', 'accuracy']].agg(['mean', 'std']).round(3)
pd.set_option('display.width', 250); print(SUM.to_string()); SUM.to_csv(f'{OUT}/SUMMARY_nested_cv.csv')
best_feats_name = R[(R.model == 'combined') & (R.wrists == 'one wrist')].groupby('motion_features').AUC.mean().idxmax()
print(f'\n(motion feature set for the app, chosen by nested-CV AUC: {best_feats_name})')
print('Published PADS reference (Varghese 2024): watch-only 78.99%, questionnaire 89.79%, stacked 91.16% balanced accuracy')

# =====================================================================================================
banner('STEP 3 · final model on all PADS people + write the app')
# =====================================================================================================
FEATS_APP = TIM4 if best_feats_name.startswith('4') else FEATS
FINAL = train_all(IDS, SEED, FEATS_APP)
CV = {nm: R[(R.motion_features == best_feats_name) & (R.model == nm) & (R.wrists.isin(['one wrist', '-']))][['AUC', 'balanced_acc', 'sensitivity', 'specificity']].mean().round(3).to_dict()
      for nm in ('motion', 'questionnaire', 'combined')}
H = W[W.participant.isin(IDS[y == 0])]; D = W[W.participant.isin(IDS[y == 1])]
REF = {f: {'healthy_p10': float(H[f].quantile(.1)), 'healthy_p90': float(H[f].quantile(.9)), 'pd_median': float(D[f].median()),
           'mean': float(W[f].mean()), 'sd': float(W[f].std())} for f in FEATS}
BANDS = {}
for nm in ('motion', 'questionnaire', 'combined'):
    thr = FINAL['thr'][nm]; BANDS[nm] = {'low': max(thr - 0.15, 0.02), 'high': min(thr + 0.15, 0.98), 'thr': thr}
QW = pd.Series(FINAL['quest'].coef_[0], index=QCOLS)
BUNDLE = {'final': FINAL, 'motion_feats': FEATS_APP, 'question_cols': QCOLS, 'question_text': {c: QTEXT.get(c, c) for c in QCOLS},
          'question_weight': QW.to_dict(), 'still_tasks': STILL, 'ref': REF, 'bands': BANDS, 'cv': CV, 'n_people': int(len(IDS)),
          'still_acc_std_p99': float(PR[PR.task.isin(STILL)].acc_std.quantile(.99)), 'built': datetime.date.today().isoformat()}
joblib.dump(BUNDLE, f'{OUT}/neurosense_check_v2.joblib')
open(f'{OUT}/requirements.txt', 'w').write('gradio\nnumpy\npandas\nscipy\nscikit-learn\nmatplotlib\njoblib\n')
print('app model metrics (nested CV, one wrist):', json.dumps(CV))

APP_SRC = r'''
import os, re, tempfile, datetime
import numpy as np, pandas as pd, joblib, gradio as gr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import neurosense_features as NF
HERE = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else APP_DIR
B = joblib.load(os.path.join(HERE, 'neurosense_check_v2.joblib')); F = B['final']
DISCLAIMER = ("**Research prototype. Not a diagnosis.** NeuroSense-Check is a student research project, not a medical device, "
              "and not FDA/CE cleared. Only a neurologist can diagnose Parkinson's disease. If you are worried, see a doctor whatever this says.")
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
def instruction(task):
    t = task.lower()
    if 'relax' in t and 'task' in t: return 'Rest + counting', 'Sit, hands resting on your thighs. Count backwards from 100 in 7s, out loud, for 20 s.'
    if 'relax' in t: return 'Rest', 'Sit comfortably, hands resting on your thighs, fully relaxed, for 20 s.'
    if 'stretch' in t: return 'Arms out', 'Stretch both arms straight out in front at shoulder height and hold still for 20 s.'
    if 'weight' in t: return 'Hold a weight', 'Hold a ~1 kg object (full water bottle) with the arm out in front, still, for 20 s.'
    return task, f'Do the "{task}" task for 20 s, keeping the watch hand still.'
SLOTS = []
for t in B['still_tasks']:
    n, txt = instruction(t)
    if n not in [s[0] for s in SLOTS]: SLOTS.append((n, txt))
SLOTS = SLOTS[:4]
QLABELS = [f"{B['question_text'][c]}" for c in B['question_cols']]

def _t(v):
    t = pd.to_numeric(pd.Series(v), errors='coerce').to_numpy(float)
    if np.isnan(t).all(): t = pd.to_datetime(pd.Series(v), errors='coerce').astype('int64').to_numpy(float) / 1e9
    dt = np.nanmedian(np.diff(t)); t = t / 1e9 if dt > 1e5 else (t / 1e3 if dt > 0.5 else t); return t - np.nanmin(t)
def read_acc(path):
    """accepts: PADS 7-column file, any CSV with time + accelerometer x/y/z columns (e.g. Sensor Logger Accelerometer.csv)"""
    d = pd.read_csv(path, sep=None, engine='python')
    if all(re.fullmatch(r'-?[\d.eE+-]+', str(c).strip()) for c in d.columns):
        d = pd.read_csv(path, header=None, sep=None, engine='python'); return _t(d.iloc[:, 0]), d.iloc[:, 1:4].to_numpy(float), 'PADS-style file'
    cols = {c: str(c).strip().lower() for c in d.columns}
    def pick(words):
        out = []
        for ax in 'xyz':
            h = [c for c, l in cols.items() if (not words or any(w in l for w in words)) and (l == ax or re.search(rf'(^|[_\s.\-]){ax}($|[_\s.\-(])|{ax}$', l))]
            out.append(h[0] if h else None)
        return out if all(out) else None
    xyz = pick(['acc', 'accel', 'useracc']) or pick([])
    if xyz is None: raise ValueError('no accelerometer x/y/z columns found')
    tc = next((c for o in ['seconds_elapsed', 'time', 'timestamp', 'loggingtime', 'sec'] for c in d.columns if o in str(c).lower()), d.columns[0])
    return _t(d[tc]), d[xyz].to_numpy(float), 'accelerometer columns found'
def unit_of(acc):
    mag = np.linalg.norm(acc, axis=1); md = np.nanmedian(mag)
    if md > 5: return 'm/s2', ''
    if 0.5 <= md <= 1.5: return 'g', ''
    return ('m/s2' if np.nanpercentile(mag, 95) > 2.5 else 'g'), ' · gravity already removed by the app, unit guessed'

def motion_score(files_per_slot):
    feats, q = [], []
    for (name, _), files in zip(SLOTS, files_per_slot):
        if not files: continue
        path = files[0] if isinstance(files[0], str) else files[0].name
        try:
            t, acc, how = read_acc(path); unit, note = unit_of(acc); f = NF.acc_features(t, acc, unit)
            if f is None: q.append(f'❌ **{name}**: too short or sampled below 40 Hz'); continue
            msg = f'✅ **{name}**: {f["seconds"]:.0f} s at {f["native_fs"]:.0f} Hz ({how}{note})'
            if f['seconds'] < 10: msg += ' · ⚠️ please record 20 s'
            if f['acc_std'] > B['still_acc_std_p99']: msg += ' · ⚠️ a lot of movement for a still test, please repeat'
            q.append(msg); feats.append(f)
        except Exception as e:
            q.append(f'❌ **{name}**: {e}')
    if not feats: return None, None, q
    row = pd.DataFrame(feats)[NF.FEATS].mean().to_frame().T
    p = float(F['motion'].predict(row)[0])
    z = max(abs((float(row[f].iloc[0]) - B['ref'][f]['mean']) / (B['ref'][f]['sd'] or 1)) for f in B['motion_feats'])
    if z > 4: q.append('⚠️ these recordings look unusual compared with the study data (different watch/app?): motion result less reliable')
    return p, row, q

def band(p, nm):
    b = B['bands'][nm]; return 'Low' if p < b['low'] else ('Higher' if p >= b['high'] else 'Unclear')
def gauge(scores):
    fig, ax = plt.subplots(figsize=(7, 0.9 + 0.7 * len(scores)))
    for i, (nm, p) in enumerate(scores.items()):
        b = B['bands'][nm]
        ax.barh(i, b['low'], color='#18938F', alpha=.35); ax.barh(i, b['high'] - b['low'], left=b['low'], color='#FFC145', alpha=.45)
        ax.barh(i, 1 - b['high'], left=b['high'], color='#EE6352', alpha=.4); ax.plot([p, p], [i - .4, i + .4], color='#1E2350', lw=4)
    ax.set_yticks(range(len(scores))); ax.set_yticklabels([n.capitalize() for n in scores]); ax.set_xlim(0, 1); ax.set_xlabel('score (0 - 1)')
    ax.invert_yaxis(); plt.tight_layout(); return fig

def run(consent, answers, *args):
    files, hist = list(args[:-1]), args[-1] or []
    if not consent: return '### Please tick the consent box first.', None, '', '', hist, None, None
    yes = set(answers or []); qv = pd.DataFrame([[1 if QLABELS[i] in yes else 0 for i in range(len(QLABELS))]], columns=B['question_cols'])
    pq = float(F['quest'].predict_proba(qv)[0, 1]); pm, row, quality = motion_score(files)
    scores = {'questionnaire': pq}
    if pm is not None:
        scores['motion'] = pm; scores['combined'] = float(F['meta'].predict_proba(np.c_[[logit(pm)], [logit(pq)]])[0, 1])
    main = 'combined' if 'combined' in scores else 'questionnaire'; bd = band(scores[main], main)
    head = {'Low': '## 🟢 Low signal of Parkinson-like symptoms', 'Unclear': '## 🟡 Unclear: repeat on another day',
            'Higher': '## 🔴 Higher signal of Parkinson-like symptoms'}[bd]
    adv = {'Low': 'Your answers and movement looked similar to healthy people in our study. This does not rule anything out: if you have symptoms, see a doctor.',
           'Unclear': 'The result is in the middle. Repeat the tests on 2-3 different days. If you have symptoms, see a doctor.',
           'Higher': "Your result looked more like people with Parkinson's in our study. This is NOT a diagnosis: please book a visit with a neurologist and take the report."}[bd]
    if pm is None: adv += ' You only answered the questions: adding the watch tests makes the result stronger.'
    cv = B['cv'][main]
    perf = (f"**How good is this?** Tested on people it never trained on ({B['n_people']} in the study): {main} model AUC {cv['AUC']:.2f}, "
            f"found {cv['sensitivity'] * 100:.0f}% of Parkinson's and cleared {cv['specificity'] * 100:.0f}% of healthy people. "
            "The study had far more Parkinson's patients than the general public, so for most people the real chance is lower.")
    res = f"{head}\n\n" + ' · '.join(f'{k.capitalize()} score **{v:.2f}**' for k, v in scores.items()) + f"\n\n{adv}"
    top = [QLABELS[i] for i in range(len(QLABELS)) if QLABELS[i] in yes and B['question_weight'][B['question_cols'][i]] > 0]
    why = '**Answers that pushed the score up:** ' + ('; '.join(top[:6]) if top else 'none') + '\n\n'
    if row is not None:
        why += '| Movement measure | You | Healthy range (10-90%) | Typical Parkinson\'s |\n|---|---|---|---|\n'
        for f in B['motion_feats']:
            r = B['ref'][f]; v = float(row[f].iloc[0]); flag = '' if r['healthy_p10'] <= v <= r['healthy_p90'] else ' ⚠️'
            why += f"| {f.replace('acc_', '').replace('_', ' ')} | **{v:.3g}**{flag} | {r['healthy_p10']:.3g} – {r['healthy_p90']:.3g} | {r['pd_median']:.3g} |\n"
    now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
    hist = hist + [{'date': now, **{f'{k}_score': round(v, 3) for k, v in scores.items()}, 'result': bd, 'symptoms_yes': len(yes)}]
    rep = tempfile.NamedTemporaryFile(delete=False, suffix='.md', prefix='NeuroSense_report_').name
    open(rep, 'w').write(f'# NeuroSense-Check report\n\n{now}\n\n{res}\n\n## Recording quality\n\n' + ('\n\n'.join(quality) or 'No watch tests.') +
                         f'\n\n## What drove it\n\n{why}\n\n{perf}\n\n---\n{DISCLAIMER}\n')
    return res, gauge(scores), '\n\n'.join(quality) or 'No watch tests uploaded.', why + '\n\n' + perf, hist, pd.DataFrame(hist), rep

with gr.Blocks(title='NeuroSense-Check') as demo:
    gr.Markdown('# 🧠 NeuroSense-Check\n### 2-minute Parkinson\'s screening: 30 quick questions + optional smartwatch still-hand tests')
    gr.Markdown(DISCLAIMER)
    consent = gr.Checkbox(label='I understand this is a research prototype, not a diagnosis, and agree to my answers/files being analysed in this session only.')
    with gr.Tab('1 · Questions (1 min)'):
        gr.Markdown('Tick every statement that has been true for you **in the last month**.')
        answers = gr.CheckboxGroup(QLABELS, label='Symptoms')
    with gr.Tab('2 · Watch tests (optional, 1-2 min)'):
        gr.Markdown('Wear a smartwatch and record the **accelerometer** for 20 s per test with a sensor-logging app '
                    '(e.g. *Sensor Logger*), then upload one CSV per test. Sit down for all tests.\n\n' +
                    '\n'.join(f'{i + 1}. **{n}**: {t}' for i, (n, t) in enumerate(SLOTS)))
        boxes = [gr.File(label=f'{n}', file_count='multiple') for n, _ in SLOTS]
    go = gr.Button('See my result', variant='primary')
    res = gr.Markdown(); plot = gr.Plot(label='Scores')
    with gr.Accordion('Recording quality', open=False): qual = gr.Markdown()
    with gr.Accordion('What drove the result', open=False): why = gr.Markdown()
    report = gr.File(label='Download report (take it to your doctor)')
    with gr.Accordion('My checks this session', open=False): table = gr.Dataframe()
    hist = gr.State([])
    go.click(run, [consent, answers] + boxes + [hist], [res, plot, qual, why, hist, table, report])
'''
open(f'{OUT}/app.py', 'w').write(APP_SRC)
print(f'saved: {OUT}/app.py · neurosense_check_v2.joblib · neurosense_features.py · requirements.txt')
if os.environ.get('NS_NO_LAUNCH') != '1':
    os.chdir(OUT); G_ = {'APP_DIR': OUT, '__name__': 'neurosense_app'}
    exec(compile(APP_SRC, f'{OUT}/app.py', 'exec'), G_)
    G_['demo'].launch(share=True, debug=False)
    banner('OPEN THE PUBLIC LINK ABOVE (…gradio.live) on any phone or laptop. It works while this Colab tab is running (up to 72 h).')
