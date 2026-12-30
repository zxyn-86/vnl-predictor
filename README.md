# vballPredictor

A Python volleyball prediction model with a responsive web dashboard.

## Run the web app

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/web.py
```

Open http://127.0.0.1:8000. Starting the server exports fresh predictions from the existing processed data and saved model. Use `--skip-export` to reuse the snapshot, or `--port 8001` to change the port.

- **Matchup predictions:** choose two teams, swap their order, view the predicted winner, confidence score, decision score, and eight underlying profile features.
- **Historical predictions:** inspect 2026 holdout metrics, cumulative fixture accuracy, and a paginated match history with team and result filters.

The original command line interface remains available with `.venv/bin/python src/app.py`. Its historical option runs preprocessing, feature engineering, and training. The web interface never overwrites model artifacts.

## Refresh the hosted data

```sh
.venv/bin/python src/export_web.py
```

The exporter calls `FeatureEngineer.build_features()` and `profiles.get_matchup_features()`, then applies the existing saved scaler and Ridge classifier. It computes every ordered pair of available teams. It does not replace the prediction algorithm with JavaScript or retrain the model. The hosted site serves this generated snapshot from `web/dist/predictions.json`; after changing data or model artifacts, export again and redeploy `web`.

Historical metrics use the feature CSV and the 2026 evaluation split from `ModelTrainer`. Both team-perspective rows contribute to headline metrics. The chart and match list use one row per fixture, chosen by alphabetical team order. The model artifacts are assumed to come from the supplied training pipeline, which trains on 2021 through 2025. If you replace them, keep the evaluation split consistent.

Team names are canonicalized before fixture IDs and historical features are built. `USA` and `United States` share the `united states` identifier, combining their histories across seasons. The processed dataset, features, and saved model were rebuilt after this correction using the original training split and settings.

Confidence is the sigmoid of the decision score, not a calibrated probability. Team profiles intentionally preserve the original latest pre-match profile behavior, including its exclusion of the last available match. Profile dates are displayed, including for teams with older histories. Feature bars compare magnitudes; signed numerical values are retained for negative efficiencies.

## Design

Charcoal translucent panels and fine neutral borders echo the supplied glass dashboard. Orange highlights make primary actions, charts, and prediction results easy to find. Neutral charcoal surfaces and silver secondary data keep the orange accents distinct. The orange tab marker references the second design. The two tabs separate prospective matchups from retrospective evaluation. Responsive layouts, keyboard tab navigation, semantic tables, focus indicators, and reduced-motion support are included. No em dashes or blue-to-purple gradients are used.

## Checks

```sh
.venv/bin/python -m unittest discover -s tests
node --check web/dist/app.js
node tests/web-smoke.cjs
```

The optional WebMCP prediction tool is feature-detected and uses the same action as the visible form. Ordinary browsers do not require it.

The shared split lives in `src/evaluation.py`: training seasons 2021 through 2025, evaluation season 2026. Preprocessing accepts the Excel serial dates in the 2026 raw CSV. To rebuild from raw data, run the historical option in `src/app.py`, then run `src/export_web.py`. Earlier 2026 matches may contribute to later pre-match features, but the scaler and classifier are fitted only on 2021 through 2025.
