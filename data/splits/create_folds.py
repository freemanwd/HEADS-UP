"""
Stratified K-Fold splitting by study (not by slice).

Ensures all slices from a single study are in the same fold,
preventing data leakage between train and validation sets.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

logger = logging.getLogger("ich_pipeline")

LABEL_COLS = ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]


def create_study_level_folds(
    df: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 42,
    output_dir: str | None = None,
) -> pd.DataFrame:
    """Create stratified k-fold splits at the study level.

    Stratification is based on the "any" hemorrhage label aggregated
    to the study level (positive if any slice is positive).

    Args:
        df: DataFrame with study_instance_uid and label columns.
        n_folds: Number of folds.
        seed: Random seed.
        output_dir: Optional directory to save fold files.

    Returns:
        DataFrame with an added "fold" column.
    """
    # Aggregate labels to study level
    study_labels = (
        df.groupby("study_instance_uid")[LABEL_COLS]
        .max()
        .reset_index()
    )

    # Create stratification key from "any" column
    study_labels["strat_key"] = study_labels["any"].astype(int)

    # Stratified split
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    study_labels["fold"] = -1

    for fold_idx, (_, val_idx) in enumerate(
        skf.split(study_labels, study_labels["strat_key"])
    ):
        study_labels.loc[study_labels.index[val_idx], "fold"] = fold_idx

    # Map fold back to slice-level DataFrame
    fold_map = study_labels.set_index("study_instance_uid")["fold"]
    df = df.copy()
    df["fold"] = df["study_instance_uid"].map(fold_map).astype(int)

    # Log fold statistics
    for fold in range(n_folds):
        fold_df = df[df["fold"] == fold]
        n_studies = fold_df["study_instance_uid"].nunique()
        n_slices = len(fold_df)
        n_positive = (fold_df["any"] > 0).sum()
        logger.info(
            f"Fold {fold}: {n_studies} studies, {n_slices} slices, "
            f"{n_positive} positive ({n_positive / n_slices * 100:.1f}%)"
        )

    # Save fold assignments
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        for fold in range(n_folds):
            fold_dir = Path(output_dir) / f"fold{fold}"
            fold_dir.mkdir(exist_ok=True)

            train_studies = df[df["fold"] != fold]["study_instance_uid"].unique()
            val_studies = df[df["fold"] == fold]["study_instance_uid"].unique()
            val_filenames = df[df["fold"] == fold]["filename"].unique()

            with open(fold_dir / "train_studies.txt", "w") as f:
                f.write("\n".join(train_studies))
            with open(fold_dir / "val_studies.txt", "w") as f:
                f.write("\n".join(val_studies))
            with open(fold_dir / "val_filenames.txt", "w") as f:
                f.write("\n".join(val_filenames))

        df.to_csv(Path(output_dir) / "folds.csv", index=False)
        logger.info(f"Saved fold files to {output_dir}")

    return df
