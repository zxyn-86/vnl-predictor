import json
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from features import FeatureEngineer
from profiles import get_matchup_features


class WebPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = json.loads((ROOT / 'web/dist/predictions.json').read_text())
        cls.features = FeatureEngineer().build_features()
        cls.model = joblib.load(ROOT / 'models/ridge_classifier_model.pkl')
        cls.scaler = joblib.load(ROOT / 'models/scaler.pkl')

    def test_every_ordered_pair_matches_python_inference(self):
        teams = self.payload['teams']
        self.assertEqual(len(self.payload['matchups']), len(teams) * (len(teams)-1))
        seen = set()
        for result in self.payload['matchups']:
            a, b = result['team1'], result['team2']
            self.assertNotEqual(a, b)
            self.assertNotIn((a, b), seen)
            seen.add((a, b))
            frame = get_matchup_features(self.features, a, b)
            scaled = self.scaler.transform(frame[FeatureEngineer.FEATURE_COLUMNS])
            score = float(self.model.decision_function(scaled)[0])
            winner = a if self.model.predict(scaled)[0] == 1 else b
            self.assertEqual(result['winner'], winner)
            self.assertAlmostEqual(result['score'], score, places=12)
            self.assertAlmostEqual(result['confidence'], 1/(1+np.exp(-score)), places=12)

    def test_history_matches_evaluation_split(self):
        frame = pd.read_csv(ROOT / 'data/features/vnl_features.csv')
        holdout = frame[pd.to_datetime(frame['Y/M/D']).dt.year == 2026]
        labels = self.model.predict(self.scaler.transform(holdout[FeatureEngineer.FEATURE_COLUMNS]))
        self.assertAlmostEqual(self.payload['metrics']['accuracy'], accuracy_score(holdout.Won, labels))
        self.assertEqual(len(self.payload['history']), holdout.Match_ID.nunique())
        self.assertEqual(self.payload['testRows'], len(holdout))
        self.assertEqual(len({m['id'] for m in self.payload['history']}),len(self.payload['history']))
        for match in self.payload['history']:
            self.assertTrue(match['date'].startswith('2026-'))
            self.assertEqual(match['correct'],match['winner']==match['actual'])


if __name__ == '__main__':
    unittest.main()
