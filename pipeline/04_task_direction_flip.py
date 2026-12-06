# NeuroSense · do the "flipped" features flip because of the WATCH or because of the TASKS?
# Hypothesis: in still/holding tasks PD shows tremor (more fast movement); in vigorous tasks PD shows slowness
# (bradykinesia, less fast movement). PADS and BIOCLITE use different task mixes, so the overall sign can flip.
# Test: group each dataset's tasks by how much people move (label-free), then compare PD-vs-healthy effects
# WITHIN the same movement-intensity group across the two watches. Reads saved 11_Combined tables only.
import os, glob, numpy as np, pandas as pd
pd.set_option('display.width', 250)
try:
    from google.colab import drive
    if not os.path.exists('/content/drive/MyDrive'): drive.mount('/content/drive')
except ImportError:
    pass
RUN = sorted(glob.glob('/content/drive/MyDrive/NeuroSense_BIOCLITE_Validation/11_Combined_*/models/C_Combined_bundle.joblib'))[-1].rsplit('/models', 1)[0]
T = f'{RUN}/tables'
P = pd.read_csv(glob.glob(f'{T}/PADS_recording_features_*.csv')[0]); P['participant'] = P.participant.astype(int).astype(str); P['task_name'] = P.task
B = pd.read_csv(glob.glob(f'{T}/BIOCLITE_recording_features_*.csv')[0]); B['participant'] = B.participant.astype(str); B['task_name'] = B.exercise
Y = pd.read_csv(f'{T}/participant_features_ALL.csv', dtype={'participant': str}).set_index('participant').y
FEATS = ['gyro_dominant_freq', 'gyro_tremor_share', 'gyro_spectral_entropy', 'acc_log_jerk', 'gyro_mean', 'acc_mean', 'gyro_std']

def intensity_groups(df, name):
    """label-free: rank each task by its median gyro_mean, split into still / moderate / vigorous thirds"""
    med = df.groupby('task_name').gyro_mean.median().sort_values()
    g = pd.qcut(med.rank(method='first'), 3, labels=['still', 'moderate', 'vigorous'])
    print(f'\n{name} tasks by movement intensity (median gyro_mean, rad/s):')
    for lvl in ['still', 'moderate', 'vigorous']:
        print(f'  {lvl:9s}: ' + ', '.join(f'{t} ({med[t]:.2f})' for t in med.index if g[t] == lvl))
    return df.assign(intensity=df.task_name.map(g))
def d(x, y):
    a, b = x[y == 1].dropna(), x[y == 0].dropna()
    s = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / max(len(a) + len(b) - 2, 1))
    return (a.mean() - b.mean()) / s if s > 0 else np.nan

rows = []
for df, name in ((intensity_groups(P, 'PADS'), 'PADS'), (intensity_groups(B, 'BIOCLITE'), 'BIOCLITE')):
    for lvl in ['ALL TASKS', 'still', 'moderate', 'vigorous']:
        sub = df if lvl == 'ALL TASKS' else df[df.intensity == lvl]
        per = sub.groupby('participant')[FEATS].mean(); y = Y.reindex(per.index)
        for f in FEATS: rows.append({'dataset': name, 'tasks': lvl, 'feature': f, 'd': d(per[f], y)})
R = pd.DataFrame(rows).pivot_table(index=['feature', 'tasks'], columns='dataset', values='d').reindex(columns=['PADS', 'BIOCLITE'])
R['same_direction'] = np.sign(R.PADS) == np.sign(R.BIOCLITE)
R = R.reindex(pd.MultiIndex.from_product([FEATS, ['ALL TASKS', 'still', 'moderate', 'vigorous']], names=['feature', 'tasks']))
print("\nCohen's d (PD − healthy). Positive = higher in PD.")
print(R.round(2).to_string())
S = R.reset_index().groupby('tasks').same_direction.mean().reindex(['ALL TASKS', 'still', 'moderate', 'vigorous'])
print('\nshare of features pointing the SAME way on both watches:'); print(S.round(2).to_string())
out = RUN.replace('11_Combined', '14_TaskCheck'); os.makedirs(out, exist_ok=True); R.to_csv(f'{out}/task_dependence_effect_sizes.csv')
print(f'\nsaved {out}/task_dependence_effect_sizes.csv')
print('If "still"/"vigorous" rows agree more than "ALL TASKS", the flip is caused by TASK MIX, not by the watch.')
