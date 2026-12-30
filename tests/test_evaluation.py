import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from evaluation import split_seasons
from features import FeatureEngineer
from preprocessing import parse_match_dates, load_match_totals


class EvaluationTests(unittest.TestCase):
    def test_mixed_calendar_and_excel_dates(self):
        dates = parse_match_dates(pd.Series(['2025/6/11', '46183', '46236']))
        self.assertEqual(dates.dt.strftime('%Y-%m-%d').tolist(), ['2025-06-11', '2026-06-10', '2026-08-02'])
        with self.assertRaises(ValueError):
            parse_match_dates(pd.Series(['not a date']))

    def test_2026_numbered_totals_are_loaded_once(self):
        totals = load_match_totals(ROOT / 'data/raw/VNL/2026/VNL_Men_Team_2026.csv')
        self.assertEqual(len(totals), 232)
        self.assertFalse(totals.duplicated(['Match','Team']).any())
        self.assertTrue(totals.SET.eq(1).all())

    def test_split_excludes_other_years(self):
        frame = pd.DataFrame({'Y/M/D': pd.to_datetime([f'{year}-06-01' for year in range(2020,2028)])})
        train, test = split_seasons(frame)
        self.assertEqual(train['Y/M/D'].dt.year.tolist(), list(range(2021,2026)))
        self.assertEqual(test['Y/M/D'].dt.year.tolist(), [2026])

    def test_saved_scaler_fits_only_training_years(self):
        data = pd.read_csv(ROOT / 'data/features/vnl_features.csv')
        data['Y/M/D'] = pd.to_datetime(data['Y/M/D'])
        train, test = split_seasons(data)
        scaler = joblib.load(ROOT / 'models/scaler.pkl')
        np.testing.assert_allclose(scaler.mean_, train[FeatureEngineer.FEATURE_COLUMNS].mean())
        self.assertEqual(scaler.n_samples_seen_, len(train))
        self.assertEqual(set(train['Y/M/D'].dt.year), set(range(2021,2026)))
        self.assertEqual(set(test['Y/M/D'].dt.year), {2026})
        self.assertLess(train['Y/M/D'].max(), test['Y/M/D'].min())
