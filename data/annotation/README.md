# Manual severity annotation (RQ1 benchmark)

150 events (all 13 unstructured events + 137 TomTom incidents stratified by stored severity), identified by `id` in the study database. Only labels are published here; raw TomTom/news text is not redistributed.

| File | What it is |
|---|---|
| `gold.csv` | Gold labels used for RQ1 (`heldout_benchmark.py --gold`). |
| `annotator_B.csv` | Round 1, blind annotator B (labels only the source text). |
| `annotator_C.csv`, `annotator_D.csv` | Round 2. These annotators were shown an LLM reference label (Claude Opus) while labelling, so their labels are **LLM-assisted** and are not used as gold. Item 5191 is blank for D: the text shown in D's sheet for that item was wrong. |

**How `gold.csv` is built** (`app/experiments/gold_from_ruchi.py`): two rules from the annotation guidelines are applied to every item:

- R1: a TomTom road closure ("Closed") is `high`.
- R2: a TomTom queue with a stated delay under 15 min is `low`.

The 14 items no rule covers (mostly news) take annotator B's label. The result is 113 low, 6 medium and 31 high.

Agreement statistics: `app/experiments/round2_agreement.py`. RQ1 extras (LLM on all texts, binary low vs. disruptive): `app/experiments/rq1_extra.py`.
