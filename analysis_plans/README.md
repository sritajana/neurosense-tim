# Pre-specified analysis plans

These are the plans for the two external tests, copied unchanged from the original run folders. Each was written
by the analysis script before the external cohort's labels were opened.

| Test | Original run folder | File | SHA-256 |
| --- | --- | --- | --- |
| Monipar | `23_ThirdCohort_20261204_113423` | `monipar_plan_2026-12-04.json` | stored inside the file as `sha256` (`74318f34…`), computed over the plan without that field |
| PD-BioStampRC21 | `27_BioStamp4th_20261205_212102` | `biostamp_plan_2026-12-05.json` | `999858043710c352…` (full value in `biostamp_plan_2026-12-05.sha256`) |

## Check them yourself

```bash
sha256sum biostamp_plan_2026-12-05.json        # must equal the .sha256 file
python3 -c "import json,hashlib; d=json.load(open('monipar_plan_2026-12-04.json')); h=d.pop('sha256'); print(hashlib.sha256(json.dumps(d, indent=1).encode()).hexdigest()==h)"
```

Both checks pass. The plans were fixed before unblinding but were not lodged on a public registry, so we describe
them as pre-specified rather than pre-registered. Later re-runs of the scripts write new plan files with new
timestamps; those are not the originals and are not included here.
