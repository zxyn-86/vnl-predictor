"""Export real Python predictions for the browser, without retraining artifacts.

Run after updating the data or trained model: python src/export_web.py
"""
import json
from datetime import datetime, timezone
from itertools import permutations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from features import FeatureEngineer
from evaluation import split_seasons, TRAIN_START_YEAR, TRAIN_END_YEAR, EVALUATION_YEAR
from profiles import get_matchup_features, get_team_profile

ROOT = Path(__file__).resolve().parents[1]


def export(output=ROOT / "web" / "dist" / "predictions.json"):
    data = FeatureEngineer().build_features()
    model = joblib.load(ROOT / "models" / "ridge_classifier_model.pkl")
    scaler = joblib.load(ROOT / "models" / "scaler.pkl")
    columns = FeatureEngineer.FEATURE_COLUMNS
    teams = sorted(data.Team.unique())
    pairs = list(permutations(teams, 2))
    matrix = pd.concat([get_matchup_features(data, a, b) for a, b in pairs], ignore_index=True)
    scaled = scaler.transform(matrix[columns])
    predictions = model.predict(scaled)
    scores = model.decision_function(scaled)
    matchups = []
    for i, (a, b) in enumerate(pairs):
        matchups.append({
            "team1": a, "team2": b,
            "winner": a if predictions[i] == 1 else b,
            "confidence": float(1 / (1 + np.exp(-scores[i]))),
            "score": float(scores[i]),
            "differences": matrix.iloc[i].tolist(),
        })

    # Match the evaluation split and rows used by ModelTrainer exactly.
    evaluation = pd.read_csv(ROOT / "data" / "features" / "vnl_features.csv")
    evaluation["Y/M/D"] = pd.to_datetime(evaluation["Y/M/D"])
    training, holdout = split_seasons(evaluation)
    holdout_scaled = scaler.transform(holdout[columns])
    labels = model.predict(holdout_scaled)
    holdout["prediction"] = labels
    holdout["score"] = model.decision_function(holdout_scaled)
    metrics = {name: float(fn(holdout.Won, labels)) for name, fn in [
        ("accuracy", accuracy_score), ("precision", precision_score),
        ("recall", recall_score), ("f1", f1_score)]}
    history = []
    # Each game has two team-perspective rows. Show each fixture only once.
    fixtures = holdout.sort_values(["Y/M/D", "Match_ID", "Team"]).drop_duplicates("Match_ID")
    for _, row in fixtures.iterrows():
        winner = row.Team if row.prediction == 1 else row.VS_Team
        actual = row.Team if row.Won == 1 else row.VS_Team
        confidence = float(1 / (1 + np.exp(-row.score)))
        history.append({"id": row.Match_ID, "date": row["Y/M/D"].strftime("%Y-%m-%d"),
                        "team1": row.Team, "team2": row.VS_Team, "winner": winner,
                        "actual": actual, "correct": winner == actual,
                        "confidence": confidence if row.prediction == 1 else 1 - confidence})
    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "dataThrough": data["Y/M/D"].max().strftime("%Y-%m-%d"),
        "teams": teams, "features": FeatureEngineer.PRIOR_FEATURES,
        "profiles": {t: get_team_profile(data, t) for t in teams},
        "matchups": matchups, "history": history, "metrics": metrics,
        "trainingRows": len(training),
        "trainingStartYear": TRAIN_START_YEAR, "trainingEndYear": TRAIN_END_YEAR,
        "evaluationYear": EVALUATION_YEAR,
        "testRows": len(holdout), "window": 40,
        "profileDates": {t: data.loc[data.Team == t, "Y/M/D"].max().strftime("%Y-%m-%d") for t in teams},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"Exported {len(matchups)} matchups and {len(history)} holdout fixtures to {output}")
    print(f"Saved model evaluation: {metrics}")
    return payload


if __name__ == "__main__":
    export()
