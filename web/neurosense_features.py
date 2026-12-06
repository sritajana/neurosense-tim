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

class _LR:
    """logistic regression from saved coefficients (same maths as sklearn's predict_proba for a binary model)"""
    def __init__(self, d): self.w = np.asarray(d['coef'], float); self.b = float(d['intercept'])
    def predict_proba(self, X):
        z = np.asarray(X, float) @ self.w + self.b; p = 1 / (1 + np.exp(-z)); return np.c_[1 - p, p]

class Motion:
    """median-impute, standardise with the PADS training statistics, then logistic regression"""
    def __init__(self, d):
        self.feats = d['feats']; self.med = pd.Series(d['med'], index=self.feats)
        self.mu = pd.Series(d['mu'], index=self.feats); self.sd = pd.Series(d['sd'], index=self.feats); self.m = _LR(d)
    def predict(self, Wte):
        X = ((Wte[self.feats].fillna(self.med) - self.mu) / self.sd).to_numpy(); return self.m.predict_proba(X)[:, 1]
