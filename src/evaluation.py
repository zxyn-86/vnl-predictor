"""Shared chronological split for training and web evaluation."""
TRAIN_START_YEAR = 2021
TRAIN_END_YEAR = 2025
EVALUATION_YEAR = 2026


def split_seasons(data):
    years = data['Y/M/D'].dt.year
    training = data[years.between(TRAIN_START_YEAR, TRAIN_END_YEAR)].copy()
    testing = data[years == EVALUATION_YEAR].copy()
    if training.empty or testing.empty:
        raise ValueError(f'Expected training data for {TRAIN_START_YEAR}-{TRAIN_END_YEAR} and evaluation data for {EVALUATION_YEAR}.')
    return training, testing
