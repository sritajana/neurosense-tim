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
