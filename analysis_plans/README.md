# Pre-specified analysis plans

Copy these files here from Google Drive before publishing the repository:

| Test | Drive folder | Files |
| --- | --- | --- |
| Monipar | `NeuroSense/23_ThirdCohort_<run>/` | `PREREGISTRATION.json` (or `analysis_plan.json`), its `.sha256` |
| PD-BioStampRC21 | `NeuroSense_BIOCLITE_Validation/27_BioStamp4th_<run>/` | `PREREGISTRATION.json`, `PREREGISTRATION.sha256` (hash begins `999858043710c352`) |

Use the folders from the ORIGINAL runs (the earliest time stamps), not later re-runs.
Anyone can check a plan with `sha256sum PREREGISTRATION.json` and compare it with the `.sha256` file.
These plans were fixed before the external labels were opened but were not lodged on a public registry.
