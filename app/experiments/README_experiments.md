# Journal-revision experiments (EAAI)

All commands run from `app/` with the project environment
(`pip install -r ../req.txt` plus `torch scipy matplotlib pandas`).
`--db` defaults to `sqlite:///traffic_events.db` (the production event DB).
Outputs go to `experiments/out/` (git-ignored) unless `--out` is given.

> **Never report numbers from `experiments/out/synthetic.db`** — that DB is
> synthetic and exists only to test the scripts
> (`python -m experiments.make_synthetic_db`).

## Severity origin — read this before interpreting any severity result

TomTom incidents **do not go through the LLM** (`llm/extractor.py` →
`_direct_extract_tomtom`). Their stored `severity` is TomTom's
`magnitudeOfDelay` mapped by `ingestion/tomtom_fetcher._MAGNITUDE_SEVERITY`
(0/1 → low, 2 → medium, 3 → high, 4 = closures/undefined → low). Only
unstructured sources (news, RSS, scrapers) carry an LLM prediction. The fetcher
also writes "HIGH SEVERITY" into the text exactly when the mapping says high,
and `auto_label.py` keys on that phrase. So on TomTom events the
`auto_rule` labels and the stored severity agree on "high" **by construction**.

Consequences:
* `dataset_stats` reports a *severity origin* column and the number of events
  that were actually LLM-processed.
* `heldout_benchmark` calls the stored-severity baseline "TomTom magnitude
  mapping" on structured events and "LLM (schema-constrained)" on unstructured
  events, and reports every metric for **all / structured / unstructured**.
* Only manual (`--gold`) labels give an independent evaluation.

## Order of work

| # | Step | Command | Runtime | Fills in the paper |
|---|------|---------|---------|--------------------|
| 1 | Dataset statistics | `python -m experiments.dataset_stats` | seconds | **Table: dataset description** (`table_dataset.tex`) |
| 2 | Export annotation sample | `python -m experiments.annotation export --n 400` | seconds | — |
| 3 | **Two people label independently** `annotator_A.csv`, `annotator_B.csv` following `ANNOTATION_GUIDELINES.md` | — | ~6–8 h each for 400 items | — |
| 4 | Agreement + gold labels | `python -m experiments.annotation agree --a .../annotator_A.csv --b .../annotator_B.csv` → fill `adjudicated_severity` in `disagreements.csv` (third person) → re-run with `--adjudicated .../disagreements.csv` | seconds | **Table: inter-annotator agreement** (`table_agreement.tex`) |
| 5 | Held-out severity benchmark (manual labels) | `python -m experiments.heldout_benchmark --gold experiments/out/annotation/gold.csv --tag _gold` | ~1–3 min per seed (CPU) | **Table: severity benchmark** (`table_benchmark_gold.tex`, `table_benchmark_gold_subsets.tex`) — replaces TRB Table 6 |
| 5b | Ablations | add `--blind --tag _gold_blind`, `--no-spatial --tag _gold_nospatial`, `--use-text --tag _gold_text` | same | ablation rows / text |
| 5c | (optional) auto labels, for comparison only | `python -m experiments.heldout_benchmark --tag _auto` | same | supplementary only; prints a non-independence warning |
| 6 | Sensitivity of route decisions | `python -m experiments.sensitivity --check` (add `--wsi 6` to activate the weather parameter) | 2–6 min (first run builds candidate routes from `cache/graph.pkl`) | **Table: sensitivity** (`table_sensitivity.tex`), **Figure: tornado** (`fig_tornado.png`) |
| 7 | Prospective ground truth: collect | `nohup python -m experiments.flow_groundtruth collect --interval 20 --duration 336 --max-calls 50000 > flow.log 2>&1 &` (needs `TOMTOM_API_KEY`; resumable; run ≥2 weeks including rainy days, while the ingestion pipeline keeps filling the event DB) | 2 weeks wall-clock | — |
| 8 | Prospective ground truth: evaluate | `python -m experiments.flow_groundtruth evaluate --lag-ticks 1` | seconds | **Table: realised travel times** (`table_flow.tex`), **Figure: regret CDF** (`fig_flow.png`) |

### TomTom call budget (step 7)
Calls per tick ≈ number of distinct sampling points over all candidate routes
(≈ 12 OD × 4 routes × route_length/400 m, deduplicated within a tick).
With the default 12 OD pairs, the candidate routes have about 1,550 sampling
points per tick before deduplication (measured), so expect about 1,000–1,500
calls per tick. A 20-minute interval over 2 weeks is about 1,000 ticks, i.e.
over a million calls. **That far exceeds the free tier.** Reduce `--od` (custom CSV), increase `--interval` or `--spacing-m`,
or request research quota. `--max-calls` is a hard stop and is persisted
across restarts.

## What each script guarantees
* **heldout_benchmark** — chronological split (train strictly before the
  cutoff). The T-HAN is trained on a temporary DB copy containing only
  pre-cutoff events, and the weights are loaded explicitly for inference.
  TF-IDF+LR is fit on train labels only. All metrics are on test events only:
  mean ± s.d. over seeds, plus paired-bootstrap 95% CIs for T-HAN − baseline.
  `AutoLabelRules` scores 1.0 against `auto_rule` labels by construction; it
  is reported to make the circularity visible.
* **sensitivity** — posteriors and E[T] are identical to
  `routing/risk_model.py` (`--check` asserts this). CVaR uses Monte Carlo with
  common random numbers across parameter settings. `w_hgnn` is inert offline,
  because no HGNN probabilities are replayed. `weather_lr_max` is inert
  without `--wsi`.
* **flow_groundtruth** — decisions are logged before the flow is measured.
  Realised time is the sum of segment length / TomTom current speed, measured
  `--lag-ticks` after the decision; closed segments are set to 3 km/h.

## Tests
`python -m pytest tests -q` (synthetic, no network; `-m "not slow"` skips T-HAN training).
