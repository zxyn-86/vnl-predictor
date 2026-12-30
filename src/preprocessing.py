from pathlib import Path

import numpy as np
import pandas as pd
from team_names import normalize_team_columns

#setting up file paths for raw and processed data
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "VNL"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "vnl_cleaned.csv"


def parse_match_dates(values):
    """Read calendar strings and Excel serial dates used in the 2026 CSV."""
    text = values.astype(str).str.strip()
    serial = text.str.fullmatch(r"\d+(?:\.\d+)?")
    dates = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    dates.loc[serial] = pd.to_datetime(pd.to_numeric(text.loc[serial]), unit="D", origin="1899-12-30")
    dates.loc[~serial] = pd.to_datetime(text.loc[~serial], format="%Y/%m/%d")
    if dates.isna().any():
        raise ValueError("Match dates must not be empty.")
    return dates


def load_match_totals(path):
    data = pd.read_csv(path)
    labels = data["SET"].astype(str).str.strip().str.upper()
    if labels.eq("ALL").any():
        return data[labels.eq("ALL")].copy()
    # The 2026 export numbers its total row as 1 and individual sets as 2-6.
    totals = data[labels.eq("1")].copy()
    sets = data[~labels.eq("1")]
    keys = ["Match", "Team"]
    stats = [c for c in data if c.startswith(("SCORING_", "ATTACK_", "BLOCK_", "SERVE_", "RECEPTION_", "DIG_", "SET_")) and c not in ("SET_Won", "SET_Lost")]
    if totals.empty or totals.duplicated(keys).any():
        raise ValueError(f"Unrecognized match total rows in {path}")
    actual = totals.set_index(keys)[stats].apply(pd.to_numeric, errors="coerce").sort_index()
    expected = sets.groupby(keys)[stats].agg(lambda col: pd.to_numeric(col, errors="coerce").sum(min_count=1)).sort_index()
    if not actual.index.equals(expected.index) or not np.allclose(actual, expected, equal_nan=True):
        raise ValueError(f"Numbered total rows do not match the individual sets in {path}")
    return totals


class DataPreprocessor:
	"""Preprocesses raw VNL volleyball data into a cleaned dataset."""

	def __init__(self, raw_dir: Path = RAW_DIR, output_path: Path = OUTPUT_PATH):
		self.raw_dir = raw_dir
		self.output_path = output_path

	def clean_data(self) -> pd.DataFrame:
		"""Load all VNL match files and create the cleaned match-level dataset."""
		files = sorted(self.raw_dir.rglob("*.csv"))
		if not files:
			raise FileNotFoundError(f"No CSV files found under {self.raw_dir}")

		data = pd.concat((load_match_totals(file) for file in files), ignore_index=True)

		columns_to_drop = ["Match", "Pool", "Week", "City", "Country", "SET"]
		data = data.drop(columns=columns_to_drop, errors="ignore")
		data["Y/M/D"] = parse_match_dates(data["Y/M/D"])
		data["Season"] = data["Y/M/D"].dt.year
		data = normalize_team_columns(data)

		# filling blanks as not all matches go to 4 or 5 sets
		point_columns = [
			"Point1", "Point2", "Point3", "Point4", "Point5",
			"VS_Point1", "VS_Point2", "VS_Point3", "VS_Point4", "VS_Point5",
		]
		data[point_columns] = (
			data[point_columns]
			.replace("-", "0")
			.fillna(0)
			.apply(pd.to_numeric)
		)

		data["Match_ID"] = (
			data["Y/M/D"].astype(str)
			+ "_"
			+ data.apply(
				lambda row: "_".join(sorted([row["Team"], row["VS_Team"]])),
				axis=1,
			)
		)
		data["Won"] = (data["SET_Won"] > data["SET_Lost"]).astype(int)

		data["ATTACK_Efficiency"] = np.where(
			data["ATTACK_Attempts"] > 0,
			(data["ATTACK_Point"] - data["ATTACK_Errors"])
			/ data["ATTACK_Attempts"],
			np.nan,
		)
		data["SERVE_Efficiency"] = np.where(
			data["SERVE_Attempts"] > 0,
			(data["SERVE_Point"] - data["SERVE_Errors"])
			/ data["SERVE_Attempts"],
			np.nan,
		)
		data["RECEPTION_Efficiency"] = np.where(
			data["RECEPTION_Attempts"] > 0,
			(data["RECEPTION_Successful"] - data["RECEPTION_Errors"])
			/ data["RECEPTION_Attempts"],
			np.nan,
		)
		data["DIG_Efficiency"] = np.where(
			data["DIG_Total"] > 0,
			(data["DIG_Digs"] - data["DIG_Errors"]) / data["DIG_Total"],
			np.nan,
		)
		data["SET_Efficiency"] = np.where(
			data["SET_Attempts"] > 0,
			(data["SET_Point"] - data["SET_Errors"]) / data["SET_Attempts"],
			np.nan,
		)
		data["BLOCK_Efficiency"] = np.where(
			data["BLOCK_Touches"] > 0,
			(data["BLOCK_Point"] - data["BLOCK_Errors"]) / data["BLOCK_Touches"],
			np.nan,
		)

		

		return data.sort_values(["Y/M/D", "Match_ID"]).reset_index(drop=True)

	def save_cleaned_data(self, data: pd.DataFrame) -> None:
		"""Save cleaned data to CSV."""
		self.output_path.parent.mkdir(parents=True, exist_ok=True)
		data.to_csv(self.output_path, index=False)
		print(f"Saved {len(data)} cleaned rows to {self.output_path}")

	def run(self) -> pd.DataFrame:
		"""Execute the full preprocessing pipeline: clean and save."""
		data = self.clean_data()
		self.save_cleaned_data(data)
		return data


def main() -> None:
	preprocessor = DataPreprocessor()
	preprocessor.run()


if __name__ == "__main__":
	main()
