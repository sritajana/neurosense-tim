import os, re, tempfile, datetime
import json
import numpy as np, pandas as pd, gradio as gr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import neurosense_features as NF
HERE = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
B = json.load(open(os.path.join(HERE, 'model.json')))
F = {'motion': NF.Motion(B['final']['motion']), 'quest': NF._LR(B['final']['quest']), 'meta': NF._LR(B['final']['meta']), 'thr': B['final']['thr']}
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
    pq = float(F['quest'].predict_proba(qv[B['question_cols']].to_numpy())[0, 1]); pm, row, quality = motion_score(files)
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

demo.launch()
