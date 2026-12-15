# Data `TAD` at a same-`TIME` dose tie: Pharmpy anchor (#3422)

`ruvsearch` cuts its time-varying candidates on `Subject::time_after_dose`,
which follows Pharmpy's dose grouping. This anchor pins that grouping where a
dose and an observation share a `TIME`, in both record orders.

| File | What |
|---|---|
| `data.csv` | Ours. 10 subjects, one tie each: non-`SS` and `SS` doses, first and later doses, with and without a run-in record, sample listed before and after the dose. |
| `regenerate.py` | Ours. Runs Pharmpy's `add_time_after_dose` on `data.csv`. |
| `pharmpy_tad.csv` | Pharmpy's `TAD` for every observation row, keyed by `ID` and `DV`. |

Produced with pharmpy-core 2.4.0 on Python 3.12:

```bash
uv venv --python 3.12 pmx
VIRTUAL_ENV=pmx uv pip install pharmpy-core==2.4.0
pmx/bin/python -I regenerate.py data.csv > pharmpy_tad.csv
```

Read by `tests/ruvsearch_tad_pharmpy_anchor.rs`.
