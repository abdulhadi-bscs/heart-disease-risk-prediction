"""Build GitHub Pages data bundle from the reproducible outputs."""
import csv,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
r=ROOT/'results'; d=ROOT/'docs'
data={'summary':json.loads((r/'study_summary.json').read_text()),'evaluation':json.loads((r/'evaluation.json').read_text())}
for key,file in [('cv','cross_validation.csv'),('holdout','holdout_metrics.csv'),('welch','welch_tests.csv'),('categorical','categorical_tests.csv')]:
    with (r/file).open() as f:
        data[key]=[{k:(v if k in ('model','feature') else float(v)) for k,v in row.items()} for row in csv.DictReader(f)]
(d/'data.js').write_text('window.STUDY = '+json.dumps(data,allow_nan=False,separators=(',',':'))+';\n')
(d/'assets').mkdir(exist_ok=True)
for name in ('correlations.png','distributions.png'):
    shutil.copy2(r/name,d/'assets'/name)
print('Dashboard data built.')
