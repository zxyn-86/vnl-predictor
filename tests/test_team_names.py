import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from features import FeatureEngineer
from profiles import get_matchup_features
from team_names import canonical_team_name, normalize_team_columns


class TeamNameTests(unittest.TestCase):
    def test_alias_normalization(self):
        self.assertEqual(canonical_team_name(' USA '), 'united states')
        self.assertEqual(canonical_team_name('United States'), 'united states')
        self.assertEqual(canonical_team_name('Japan'), 'japan')

    def test_history_continues_across_name_change(self):
        rows = []
        for day, name in [('2023-07-01', 'United States'), ('2024-06-01', 'USA')]:
            for team, opponent, won in [(name, 'Japan', 1), ('Japan', name, 0)]:
                rows.append({'Y/M/D': day, 'Team': team, 'VS_Team': opponent,
                             'Match_ID': day + '_' + '_'.join(sorted([team.lower(), opponent.lower()])),
                             'Won': won, 'ATTACK_Efficiency': .5, 'SERVE_Efficiency': .1,
                             'RECEPTION_Efficiency': .4, 'BLOCK_Efficiency': .2,
                             'DIG_Digs': 10, 'DIG_Errors': 1, 'SET_Attempts': 20, 'SET_Errors': 1})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cleaned.csv'
            pd.DataFrame(rows).to_csv(path, index=False)
            result = FeatureEngineer(input_path=path).build_features()
        self.assertEqual(len(result), 2)
        usa = result[result.Team == 'united states'].iloc[0]
        self.assertEqual(usa.Prior_Win_Rate, 1)
        self.assertEqual(usa.VS_Prior_Win_Rate, 0)
        self.assertEqual(usa.Match_ID, '2024-06-01_japan_united states')
        self.assertEqual(set(result.Team), {'united states', 'japan'})
        pd.testing.assert_frame_equal(get_matchup_features(result, 'USA', 'japan'),
                                      get_matchup_features(result, 'united states', 'japan'))

    def test_both_fixture_perspectives_share_canonical_id(self):
        data = pd.DataFrame({'Team': ['USA', 'Japan'], 'VS_Team': ['Japan', 'United States'],
                             'Y/M/D': pd.to_datetime(['2025-06-01'] * 2),
                             'Match_ID': ['old_usa', 'old_united_states']})
        result = normalize_team_columns(data)
        self.assertEqual(result.Match_ID.nunique(), 1)
        self.assertEqual(result.Match_ID.iloc[0], '2025-06-01_japan_united states')
        self.assertEqual(data.Team.iloc[0], 'USA')
