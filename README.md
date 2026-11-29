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

The configured source is the Department for Transport's [Road Safety Open Data
(STATS19)](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data),
using the 2023 collisions file. The dataset listing identifies the
[UK Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
The mapping also records the direct download URL and the Great Britain coverage
used by the loader. This is police-reported personal-injury collision data, not
an exposure dataset or a complete record of all road incidents.

1. Download the original CSV outside the repository, then create the 50,000-row
   sample. The helper reads in chunks, retains only mapped columns, and uses
   uniform reservoir sampling:

   ```powershell
   Invoke-WebRequest `
     -Uri "https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-collision-2023.csv" `
     -OutFile "$HOME\Downloads\dft-road-casualty-statistics-collision-2023.csv"
   .\.venv\Scripts\python.exe prepare_real_data.py `
     --input "$HOME\Downloads\dft-road-casualty-statistics-collision-2023.csv" `
     --rows 50000
   ```

   This writes `data/real_accidents.csv`; if the source has fewer than 50,000
   records, all available rows are retained. The source CSV is not copied into
   the repository.
2. Train and run the real-data model in the same PowerShell session:

   ```powershell
   $env:DATA_MODE = "real"
   .\.venv\Scripts\python.exe train_model.py
   .\.venv\Scripts\python.exe app.py
   ```

   Keep `DATA_MODE=real` set where Flask starts. To return to the synthetic
   fallback, use `$env:DATA_MODE = "synthetic"` or open a fresh shell.

For Render, use `python app.py` as the start command and set `DATA_MODE=real`
plus an identifying `NOMINATIM_USER_AGENT` in the service environment. The app
binds to Render's `PORT`; deploy the sampled CSV, `models/real/` artifacts, and
the generated `data/processed/hotspots_real.json`, not the downloaded full
source CSV. The sample and generated artifacts are small enough to stay below
GitHub's per-file limit.

If `DATA_MODE=real` is requested but the CSV is missing, invalid, or has not yet
been used to train the loaded model, the app clearly announces the reason and
continues with the synthetic model. It never labels a synthetic model as a real
dataset model. Restart Flask after training to load the new model.

`train_model.py` writes the real model and metrics separately under
`models/real/`, and caches hotspot cells and chart summaries under
`data/processed/`. The synthetic artifacts remain available. Training uses the
oldest 70% of records for training, the next 15% for validation, and the newest
15% for testing. It does not create accident rows or no-accident examples: the
target is fatal/serious versus slight severity among the reported collisions.
Consequently, its scores and holdout metrics describe severity conditional on a
reported collision; they do not estimate the probability that a collision will
occur. Missing exposure data means neither dataset supports that interpretation.

The loader reads only the fields selected by the column mapping, so personal
columns such as names, phone numbers, and vehicle identifiers are not imported.
At startup it reports retained/dropped row counts, drop reasons, date range, and
missingness for mapped source columns. Required columns are never fabricated:
missing mappings or CSV columns stop real-data loading with a clear error.

## Data mode and routes

Set `DATA_MODE` to `synthetic` or `real`; the default is `synthetic`. Both pages
show the active mode and dataset name. Place search and reverse lookups use the
Nominatim service through the Flask endpoint, with a server-side identifying
User-Agent, cached results, and at least 1.1 seconds between upstream requests.
For deployment, set `NOMINATIM_USER_AGENT` to identify your application and
provide a valid contact or project URL, for example
`RoadSafetyIntelligence/1.0 (https://your-project.example)`. Respect the
[Nominatim usage policy](https://operations.osmfoundation.org/policies/nominatim/)
and keep the displayed OpenStreetMap attribution. Search works globally; places
outside the training coverage still receive an estimate and are labelled
“No real accident data for this region, estimate only” in real mode.

The Risk Map and Dashboard share navigation, typography, colors, and styles.

| Route | Description |
|---|---|
| `GET /` | Risk Map, search, scenario controls, and risk prediction |
| `GET /dashboard` | Dashboard, charts, hotspots, and model metrics |
| `GET /api/weather?lat=&lng=` | Live weather (with a safe weather fallback) |
| `POST /api/predict` | `{lat, lng, hour?, weather?, junction?, crossing?, signal?}` |
| `GET /api/hotspots` | Cached hotspot grid cells |
| `GET /api/model-info` | Latest saved model metrics |
| `GET /api/geocode?q=` | Nominatim place search / reverse geocoding proxy |
| `GET /api/insights` | Cached/synthetic chart aggregates |

## Model and limitations

The synthetic model estimates the relative risk of a simulated severe event.
The real model estimates fatal/serious severity among reported collisions; it
does not estimate the likelihood of an accident, because STATS19 does not
provide verified no-collision exposure records. Reporting bias, missing
coordinates, data quality, and geographic coverage limit interpretation.
Points outside the training coverage are still scored but explicitly labelled
as estimates without real regional accident data. Metrics are holdout
classification metrics, not proof of real-world predictive accuracy.

During training, junction, pedestrian-crossing, and traffic-signal fields are
decoded from the mapped STATS19 codes. For live estimates, these remain
user-supplied scenario controls; weather can be live or manually selected. A
district-only file without point coordinates is not accepted by this point-level
training workflow; it needs a separate district-level visualization and must
not be represented as precise location data.
