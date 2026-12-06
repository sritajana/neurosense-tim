# =====================================================================================
# NeuroSense · extra figures for the final report (one Colab cell, CPU, ~1 min)
#  A) Which of the 30 NMSQuest questions differ most between PD and healthy (PADS)
#  B) Direction flip by task: PD-minus-healthy movement difference vs task intensity (PADS)
#  C) ROC curves on Monipar and PD-BioStampRC21 (mixed tasks vs TIM)
#     -> C needs the Monipar cell and the BioStamp cell to have been run in THIS session
#        first (they leave P/yM and PRED/yB in memory). A and B work on their own.
# New output folder; nothing is overwritten. Uses the same Drive paths as earlier cells.
# =====================================================================================
import os, re, glob, json, time, warnings
warnings.filterwarnings('ignore')
from google.colab import drive
if not os.path.exists('/content/drive/MyDrive'): drive.mount('/content/drive')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

DR = '/content/drive/MyDrive'; ROOT = f'{DR}/NeuroSense'; BASE = f'{DR}/NeuroSense_BIOCLITE_Validation'
FIG = f'{BASE}/28_ExtraFigures_{time.strftime("%Y%m%d_%H%M%S")}'; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
GREY, BLUE, RED = '#9AA0A6', '#1F5FA8', '#C0392B'
print('Output folder:', FIG)

def pid_of(v):
    s = re.sub(r'\D', '', str(v)); return int(s) if s else None

# ---------- load PADS labels and questionnaires (same logic as the upgrade cell)
pat, qs = {}, {}
for f in glob.glob(ROOT + '/**/*.json', recursive=True):
    try: d = json.load(open(f))
    except Exception: continue
    if not isinstance(d, dict): continue
    if 'item' in d and isinstance(d['item'], list):
        pid = pid_of(d.get('subject_id', d.get('id', os.path.basename(f)))); ans = {}
        for it in d['item']:
            k = int(re.sub(r'\D', '', str(it.get('link_id', it.get('linkId', '0')))) or 0)
            a = it.get('answer')
            if isinstance(a, list): a = a[0] if a else None
            if isinstance(a, dict): a = a.get('valueBoolean', a.get('value'))
            ans[k] = 1.0 if a in (True, 'true', 'True', 1, '1', 'yes', 'Yes') else (0.0 if a is not None else np.nan)
        if pid is not None: qs[pid] = ans
    elif 'condition' in d:
        pid = pid_of(d.get('id', d.get('subject_id', os.path.basename(f))))
        if pid is not None: pat[pid] = str(d['condition']).strip().lower()
def grp(c):
    if c.startswith('healthy'): return 'HC'
    if c in ("parkinson's", 'parkinsons', "parkinson's disease", 'parkinson disease', 'pd'): return 'PD'
    return 'DD'
G = pd.Series({p: grp(c) for p, c in pat.items()})
print('Groups:', G.value_counts().to_dict(), '| questionnaires:', len(qs))

# ---------- A) questionnaire items
NMS = ['Dribbling saliva', 'Loss of taste or smell', 'Difficulty swallowing', 'Nausea or vomiting', 'Constipation', 'Bowel incontinence',
       'Incomplete bowel emptying', 'Urinary urgency', 'Getting up at night to pass urine', 'Unexplained pains', 'Unexplained weight change',
       'Forgetfulness', 'Loss of interest', 'Seeing things that are not there', 'Difficulty concentrating', 'Feeling sad or low', 'Feeling anxious',
       'Change in interest in sex', 'Difficulty having sex', 'Dizziness on standing', 'Falling', 'Daytime sleepiness', 'Difficulty sleeping at night',
       'Intense or vivid dreams', 'Acting out dreams', 'Restless legs', 'Swelling of legs', 'Excessive sweating', 'Double vision', 'Believing things that are not true']
Q = pd.DataFrame.from_dict(qs, orient='index').sort_index(axis=1)
off = 1 if Q.columns.min() == 0 else 0                     # handle 0-based or 1-based item ids
Q.columns = [f'Q{c + off}' for c in Q.columns]
Q = Q.loc[[p for p in Q.index if G.get(p) in ('PD', 'HC')]]
g = G.loc[Q.index]
pd_yes = Q[g == 'PD'].mean() * 100; hc_yes = Q[g == 'HC'].mean() * 100
T = pd.DataFrame({'PD_%yes': pd_yes, 'HC_%yes': hc_yes}); T['diff'] = T['PD_%yes'] - T['HC_%yes']
T['item'] = [NMS[int(c[1:]) - 1] if 0 < int(c[1:]) <= 30 else c for c in T.index]
T = T.sort_values('diff', ascending=False); T.round(1).to_csv(FIG + '/questionnaire_items.csv')
top = T.head(15).iloc[::-1]
# Methods: fig_questionnaire_items.png
# 1. PADS PD and healthy participants with questionnaire answers; share answering "yes" to each NMSQuest item.
# 2. Items sorted by the difference PD minus healthy; the 15 largest shown.
fig, ax = plt.subplots(figsize=(6.3, 4.6)); y = np.arange(len(top))
ax.barh(y + 0.2, top['PD_%yes'], 0.4, color=BLUE, label=f'PD (n = {(g == "PD").sum()})')
ax.barh(y - 0.2, top['HC_%yes'], 0.4, color=GREY, label=f'Healthy (n = {(g == "HC").sum()})')
ax.set_yticks(y); ax.set_yticklabels([f'{i} ({c})' for i, c in zip(top['item'], top.index)], fontsize=8)
ax.set_xlabel('Participants answering "yes" (%)'); ax.set_xlim(0, 100); ax.legend(frameon=False, loc='lower right')
ax.set_title('Questionnaire items that differ most between PD and healthy (PADS)', loc='left', fontsize=10)
fig.savefig(FIG + '/fig_questionnaire_items.png'); plt.close(fig)
print('\nA) top items:\n', T.head(10)[['item', 'PD_%yes', 'HC_%yes', 'diff']].round(1).to_string())

# ---------- B) direction flip by task (PADS, from the cached 30 Hz task features)
CACHE = sorted(glob.glob(BASE + '/*/tables/PADS_acc30_task_features_v1.csv'))
if CACHE:
    PT = pd.read_csv(CACHE[-1]); PT = PT.groupby(['pid', 'task'])[['std']].mean().reset_index()
    PT['g'] = PT['pid'].map(G); PT = PT[PT['g'].isin(['PD', 'HC'])]
    rows = []
    for task, d in PT.groupby('task'):
        a, b = d.loc[d.g == 'PD', 'std'], d.loc[d.g == 'HC', 'std']
        sd = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
        rows.append(dict(task=task, intensity=d['std'].median(), effect=(a.mean() - b.mean()) / sd))
    E = pd.DataFrame(rows).sort_values('intensity').reset_index(drop=True); E.round(3).to_csv(FIG + '/task_direction.csv', index=False)
    k = max(1, len(E) // 3)
    # Methods: fig_task_direction.png
    # 1. PADS PD and healthy participants; movement SD of the 30 Hz accelerometer magnitude per task, averaged over wrists.
    # 2. Bar = standardised difference (PD minus healthy, Cohen's d) per task; tasks ordered by median movement (label-free).
    # 3. Shading marks the still (lowest third) and vigorous (highest third) TIM blocks.
    fig, ax = plt.subplots(figsize=(6.3, 3.2)); x = np.arange(len(E))
    ax.axvspan(-0.5, k - 0.5, color=BLUE, alpha=0.08); ax.axvspan(len(E) - k - 0.5, len(E) - 0.5, color=RED, alpha=0.08)
    ax.bar(x, E['effect'], color=[BLUE if v > 0 else RED for v in E['effect']])
    ax.axhline(0, color='#555', lw=0.8); ax.set_xticks(x); ax.set_xticklabels(E['task'], rotation=40, ha='right', fontsize=8)
    ax.set_ylabel('PD minus healthy (Cohen\'s d)'); ax.set_xlabel('Tasks ordered from stillest to most vigorous (no labels used)')
    ax.text(k / 2 - 0.5, ax.get_ylim()[1] * 0.92, 'still', ha='center', fontsize=8, color=BLUE)
    ax.text(len(E) - k / 2 - 0.5, ax.get_ylim()[1] * 0.92, 'vigorous', ha='center', fontsize=8, color=RED)
    ax.set_title('PD moves more in still tasks and less in vigorous tasks (PADS)', loc='left', fontsize=10)
    fig.savefig(FIG + '/fig_task_direction.png'); plt.close(fig)
    print('\nB) task effects (ordered by intensity):\n', E.round(3).to_string(index=False))
else:
    print('\nB) skipped: PADS_acc30_task_features_v1.csv not found (run the BioStamp cell once first).')

# ---------- C) ROC curves (needs earlier cells in this session)
def roc_panel(ax, y, preds, title):
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p); a = roc_auc_score(y, p)
        tim = 'TIM' in name and 'tremor' not in name.lower() and '4' not in name
        ax.plot(fpr, tpr, color=BLUE if tim else GREY, lw=2 if tim else 1.3, ls='-' if tim else '--', label=f'{name} (AUC {a:.3f})')
    ax.plot([0, 1], [0, 1], color='#bbb', lw=0.8); ax.set_xlabel('1 − specificity'); ax.set_ylabel('Sensitivity')
    ax.set_title(title, loc='left', fontsize=10); ax.legend(frameon=False, fontsize=7, loc='lower right'); ax.set_aspect('equal')
panels = []
if 'yM' in globals() and 'P' in globals() and isinstance(P, dict): panels.append(('Monipar (21 PD, 7 HC)', np.asarray(yM), P))
if 'yB' in globals() and 'PRED' in globals(): panels.append(('PD-BioStampRC21 (17 PD, 17 HC)', np.asarray(yB), PRED))
if panels:
    # Methods: fig_external_roc.png
    # 1. Models trained on PADS only and tested once on each external cohort (predictions from the earlier cells).
    # 2. ROC curve per feature set; blue solid = TIM still + vigorous, grey dashed = other sets.
    fig, axs = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.4), squeeze=False)
    for ax, (t, y, pr) in zip(axs[0], panels):
        roc_panel(ax, y, {k: np.asarray(v) for k, v in pr.items() if len(np.asarray(v)) == len(y)}, t)
    fig.tight_layout(); fig.savefig(FIG + '/fig_external_roc.png'); plt.close(fig)
    print('\nC) ROC figure saved for:', [t for t, _, _ in panels])
else:
    print('\nC) skipped: run the Monipar cell and/or the BioStamp cell in this session first, then this cell again.')

print('\nDone. Figures in:', FIG)
for f in sorted(glob.glob(FIG + '/*.png')): print(' ', os.path.basename(f))
print('→ Download the PNGs from that folder (or screenshot them).')
