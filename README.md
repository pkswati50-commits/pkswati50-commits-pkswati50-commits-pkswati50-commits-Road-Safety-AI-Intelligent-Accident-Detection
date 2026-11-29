# Road Safety Intelligence

Flask application for road-risk estimates, hotspot mapping, and accident analytics.
The map uses Leaflet; dashboard charts use Chart.js. Model scores are estimates,
not safety guarantees.

## Quick start: synthetic demo

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:5000`. The default `DATA_MODE` is `synthetic`; the interface
labels this data as synthetic and does not describe it as real accident history.
Training creates the model artifacts in `models/`; run it once before starting
the app. Use the virtual-environment Python command above if Windows blocks
`pip.exe` or the system Python launcher.

## Use a real accident dataset

The project does not include or download accident records. Obtain a CSV directly
from a dataset publisher or other source that permits your intended use. The
previous demo instructions used the
[Kaggle US Accidents dataset listing](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents)
as one example source. Verify the licence and attribution obligations displayed
for the exact dataset version before use. Licence terms are dataset-specific and
must not be guessed; put the verified licence, source URL, and dataset name in
`data/column_mapping.json`. Since no dataset is bundled or selected here, the
sample mapping intentionally says `Configure...` instead of claiming a licence.

1. Place your CSV at `data/real_accidents.csv`.
2. Edit `data/column_mapping.json` to map your column names. Required data are a
   timestamp (one `date_time` column, or both `date` and `time`), latitude,
   longitude, and severity. Optional weather, junction, crossing, traffic signal,
   and road type fields can be mapped or left unmapped. Unmapped optional inputs
   use documented defaults.
3. Configure `expected_region` for your dataset's geographic bounds. Coordinates
   outside it are excluded; the trained model separately records its actual
   training coverage bounding box.
4. In PowerShell, select real mode and train:

   ```powershell
   $env:DATA_MODE = "real"
   .\.venv\Scripts\python.exe train_model.py
   .\.venv\Scripts\python.exe app.py
   ```

   Keep `DATA_MODE=real` set in the environment where Flask starts. To use the
   Python entry point instead, run `python app.py`.

If `DATA_MODE=real` is requested but the CSV is missing, invalid, or has not yet
been used to train the loaded model, the app clearly announces the reason and
continues with the synthetic model. It never labels a synthetic model as a real
dataset model. Restart Flask after training to load the new model.

`train_model.py` writes compatible real-model artifacts and metrics to
`models/real/`, and caches severity-weighted hotspot cells and real-data chart
summaries in `data/processed/`. This keeps the included synthetic model available
when switching `DATA_MODE` back to `synthetic`. The training split is time-ordered. It creates one comparison
negative sample per accident by selecting an observed accident grid cell and an
independently sampled time. These are generated comparison examples, not observed
no-accident reports or fabricated accident records. The dashboard identifies them
as generated samples in About the data.

The loader reads only the fields selected by the column mapping, so personal
columns such as names, phone numbers, and vehicle identifiers are not imported.
At startup it reports retained/dropped row counts, drop reasons, date range, and
missingness for mapped source columns. Required columns are never fabricated:
missing mappings or CSV columns stop real-data loading with a clear error.

## Data mode and routes

Set `DATA_MODE` to `synthetic` or `real`; the default is `synthetic`. Both pages
show the active mode and its source details. The synthetic warning is displayed
only when the active model/data is synthetic. The Risk Map and Dashboard share
navigation, typography, colors, and styles.

| Route | Description |
|---|---|
| `GET /` | Risk Map, search, scenario controls, and risk prediction |
| `GET /dashboard` | Dashboard, charts, hotspots, and model metrics |
| `GET /api/weather?lat=&lng=` | Live weather (with a safe weather fallback) |
| `POST /api/predict` | `{lat, lng, hour?, weather?, junction?, crossing?, signal?}` |
| `GET /api/hotspots` | Cached hotspot grid cells |
| `GET /api/model-info` | Latest saved model metrics |
| `GET /api/insights` | Cached/synthetic chart aggregates |

## Model and limitations

The model estimates the relative risk of a severe event under the supplied
conditions. Real accident datasets contain events, not verified exposure or
no-accident observations; generated comparison samples cannot replace exposure
data. Reporting bias, missing coordinates, data quality, and geographic coverage
limit interpretation. Points outside the training bounding box show a low-
confidence warning. Metrics from synthetic data are not real-world accuracy.

Road features (junction, crossing, signal) remain user-supplied scenario controls.
Weather can be live or manually selected. A district-only file without point
coordinates is not accepted by this point-level training workflow; it needs a
separate district-level visualization and must not be represented as precise
location data.
