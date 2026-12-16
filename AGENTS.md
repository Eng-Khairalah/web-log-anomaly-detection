# AGENTS.md — Durable Working Instructions

This file is the durable entry point for every contributor and AI agent working on this repository.
After any interruption or context reset: read this file, then `PROJECT_STATUS.md`, then inspect
`git status`, recent commits and the current test state before editing anything.

## 1. Project identity

- **Title:** Uygulama Katmanı Log Analizi ve Isolation Forest ile Anomali Tespiti
- **Course:** Yazılım Güvenliği (Software Security) semester project
- **Repository:** https://github.com/Eng-Khairalah/web-log-anomaly-detection (private)
- **Authoritative requirements:**
  - `2026_Donem_Projesi.pdf` (instructor's assignment: 8 stages, deliverables, grading)
  - `Yazilim_Guvenligi_Proje_Calisma_Plani.docx` (work plan, Person 1 / Person 2 division, branch rules)
- **Requirement traceability:** `docs/REQUIREMENTS_TRACEABILITY.md`

## 2. Responsibilities and file ownership

### Person 1 — Data and Machine Learning (owner of this branch: `feature/ml-pipeline`)

Owned deliverables (implemented on `feature/ml-pipeline`):

- `src/dataset_loader.py`, `src/feature_extractor.py`, `src/preprocessor.py`,
  `src/train_model.py`, `src/predictor.py`, `src/evaluate.py`
- Supporting ML/data modules (e.g. `src/behavioral_data.py`) and dataset scripts under `scripts/`
- `models/isolation_forest.joblib`, `models/model_metadata.json`,
  `models/isolation_forest_behavioral.joblib`, `models/model_metadata_behavioral.json`
- `tests/test_dataset_loader.py`, `tests/test_feature_extractor.py`, `tests/test_preprocessor.py`,
  `tests/test_model.py`, `tests/test_behavioral_model.py`, `tests/test_evaluate.py`, `tests/fixtures/`
- `data/fixtures/` controlled offline simulation fixtures
- `reports/person1_report.md`, `reports/person1_report.docx`, `reports/figures/`, `reports/metrics/`
- `docs/DATASET.md`, `docs/MODEL_CARD.md`, `docs/HANDOFF_PERSON2.md`
- Shared bootstrap documents: `README.md`, `AGENTS.md`, `PROJECT_STATUS.md`,
  `docs/ARCHITECTURE.md`, `docs/INTEGRATION_CONTRACT.md`, `docs/REQUIREMENTS_TRACEABILITY.md`
- `.github/workflows/ci.yml`

### Person 2 — Software and Security System (branch: `feature/log-detection`)

Reserved files. **Person 1 must never create, modify or delete these production modules:**

- `src/log_reader.py`, `src/log_parser.py`, `src/log_simulator.py`, `src/stream_detector.py`,
  `src/alert_manager.py`, `main.py`, `app.py` (optional Streamlit dashboard)
- `tests/test_log_parser.py`, `tests/test_integration.py`
- `sample_access.log`, `alerts.log`
- Report sections 1, 5, 6, 7, 9

Person 1 may define interfaces and small isolated fixtures for validating the prediction API, but
must not implement Person 2's production modules. Person 2's branch `feature/log-detection` must not
be modified by Person 1 after its initial creation from `main`.

## 3. Branching and Git workflow

- `main`: reviewed, stable shared baseline only.
- `feature/ml-pipeline`: Person 1 development branch (all Person 1 work happens here).
- `feature/log-detection`: Person 2 development branch; do not touch.
- Commit messages: English, imperative, conventional prefixes
  (`feat:`, `fix:`, `test:`, `docs:`, `chore:`, `refactor:`).
- Never use `git push --force`, history rewriting, or destructive resets.
- Push every verified milestone to `origin/feature/ml-pipeline`; verify with `git status` /
  `git log origin/feature/ml-pipeline..HEAD`.
- Never commit: `.venv/`, raw CSIC dataset files (`data/raw/*`), processed dataset dumps,
  secrets, tokens, real personal data, unrelated logs.
- The final integration goes through a Pull Request `feature/ml-pipeline` → `main`; do not merge
  without owner review/authorization.
- Before editing shared files (`README.md`, `docs/ARCHITECTURE.md`, `docs/INTEGRATION_CONTRACT.md`,
  `PROJECT_STATUS.md`, `AGENTS.md`, `requirements.txt`), check for remote changes on `main`.

## 4. Environment and commands (Windows PowerShell, project root)

```powershell
# Environment already created at .venv (Python 3.13.5)
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Dataset acquisition (CSIC 2010 -> data/raw, checksum verified)
python scripts/acquire_dataset.py

# Train primary model (+ optional synthetic behavioral model)
python -m src.train_model --include-behavioral

# Final held-out evaluation, scenario evaluation and figures
python -m src.evaluate

# Tests and lint
python -m pytest -v
ruff check .
ruff format --check .

# Regenerate report DOCX
python scripts/build_report_docx.py
```

Linux/macOS equivalents: `source .venv/bin/activate`, then the same `python ...` commands.

## 5. Architectural non-negotiables

1. **No fabricated data, metrics, citations or executions.** Every number in docs/reports must come
   from an executed script and stored JSON/CSV under `reports/metrics/`.
2. **One shared feature extraction/preprocessing path** for training and inference
   (`src/feature_extractor.py` + `src/preprocessor.py`). Training-serving parity is mandatory.
3. **Two clearly separated profiles:**
   - `core-http-v1` — primary; trainable on real CSIC 2010 and usable from standard access logs.
     Features derived only from `method` and `url`. Body, status, IP, timestamps and rates are
     *not* used (they do not exist in CSIC 2010 and/or standard access logs).
   - `behavioral-v1` — supplementary, synthetic-only model for directory-scan/behavioral detection.
     Adds `status_code`, `request_rate`, `failed_request_ratio`. Never mix its metrics with CSIC
     real-data metrics.
4. **Score direction:** `anomaly_score = -IsolationForest.score_samples(X)`; larger = more anomalous.
   `is_anomaly = anomaly_score > threshold` (strict). Score is not a probability.
5. **Leakage prevention:** preprocessor is fit on training data only; validation is used for
   hyperparameter selection and threshold calibration; the held-out test partition is never used
   for model selection. Threshold is calibrated on validation only.
6. **Model artifacts:** Joblib bundle contains fitted `Pipeline(preprocessor, IsolationForest)`,
   threshold, profile, feature schema and model version. Only deserialize trusted local artifacts.
7. **Raw IP addresses, user agents, bodies, timestamps** are accepted by the contract but are not
   numeric model features.

## 6. Documentation rules

- `README.md`, installation/usage docs, academic report and handoff docs: **Turkish**.
- Code identifiers, commit messages, docstrings in code: **English**.
- CLI/app messages intended for end users: Turkish where appropriate.
- Academic report sections owned by Person 1: Bölüm 2, 3, 4, 8
  (`reports/person1_report.md` + `.docx`). Do not write Person 2's sections.
- Keep `PROJECT_STATUS.md` updated after every milestone (actual commands/tests/results only).
- Keep `docs/INTEGRATION_CONTRACT.md` versioned; any breaking change requires a new version note.

## 7. Continuation protocol after a reset

1. Read `AGENTS.md` (this file) and `PROJECT_STATUS.md`.
2. Run `git status`, `git log --oneline -8`, `git branch -vv`.
3. Read the "Next exact implementation steps" and "Current blockers" in `PROJECT_STATUS.md`.
4. Run `python -m pytest -q` to confirm the current baseline before adding work.
5. Continue from the first incomplete milestone; never redo verified completed work.
