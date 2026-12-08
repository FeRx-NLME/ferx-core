# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regenerate pharmpy_tad.csv: Pharmpy's add_time_after_dose on data.csv.

    uv venv --python 3.12 pmx && VIRTUAL_ENV=pmx uv pip install pharmpy-core==2.4.0
    pmx/bin/python -I regenerate.py data.csv > pharmpy_tad.csv

Writes the observation rows only (EVID 0), keyed by ID and DV (DV is unique
within a subject), with Pharmpy's TAD.
"""
import sys

from pharmpy.modeling import add_time_after_dose, create_basic_pk_model

model = add_time_after_dose(create_basic_pk_model('iv', dataset_path=sys.argv[1]))
df = model.dataset
obs = df[df['EVID'] == 0]
print('ID,TIME,DV,TAD')
for _, r in obs.iterrows():
    print(f"{int(r['ID'])},{r['TIME']:g},{r['DV']:g},{float(r['TAD'])!r}")
