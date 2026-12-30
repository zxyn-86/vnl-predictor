"""Canonical team identifiers shared by data preparation and predictions."""

TEAM_ALIASES = {"usa": "united states"}


def canonical_team_name(name):
    normalized = name.strip().lower()
    return TEAM_ALIASES.get(normalized, normalized)


def normalize_team_columns(data):
    """Return a copy with consistent team names and fixture identifiers."""
    data = data.copy()
    for column in ("Team", "VS_Team"):
        data[column] = data[column].map(canonical_team_name)
    if "Match_ID" in data.columns:
        data["Match_ID"] = (
            data["Y/M/D"].dt.strftime("%Y-%m-%d")
            + "_"
            + data.apply(
                lambda row: "_".join(sorted([row["Team"], row["VS_Team"]])),
                axis=1,
            )
        )
    return data
