"""Freeze the AI4I split and expose training rows for exploratory analysis."""

import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from maintai_ml.data import (
    CSV_NAME,
    INPUT_COLUMNS,
    TARGET_COLUMN,
    DatasetValidationError,
    validate_dataset,
)

MANIFEST_NAME = "ai4i-split.json"
TEST_SEED = 42
VALIDATION_SEED = 43
FOLD_COUNT = 5
FROZEN_MEMBERSHIP_SHA256 = "4b99a35419953de254c050210b7d28c6229150c8b24c73e5b718abd89173afaf"


def input_groups(frame: pd.DataFrame) -> pd.Series:
    """Assign identical raw inputs to the same group for splits and cross-validation."""
    return frame.groupby(list(INPUT_COLUMNS), sort=False).ngroup()


def make_partition_ids(frame: pd.DataFrame) -> dict[str, list[int]]:
    """Take one group-stratified fold for test and one development fold for validation."""
    ordered = frame.sort_values("UDI", ignore_index=True)
    groups = input_groups(ordered)
    outer = StratifiedGroupKFold(n_splits=FOLD_COUNT, shuffle=True, random_state=TEST_SEED)
    development_indices, test_indices = next(outer.split(ordered, ordered[TARGET_COLUMN], groups))

    development = ordered.iloc[development_indices]
    inner = StratifiedGroupKFold(n_splits=FOLD_COUNT, shuffle=True, random_state=VALIDATION_SEED)
    train_indices, validation_indices = next(
        inner.split(development, development[TARGET_COLUMN], groups.iloc[development_indices])
    )
    return {
        "train": development.iloc[train_indices]["UDI"].tolist(),
        "validation": development.iloc[validation_indices]["UDI"].tolist(),
        "test": ordered.iloc[test_indices]["UDI"].tolist(),
    }


def membership_sha256(partitions: dict[str, list[int]]) -> str:
    """Hash the partition names and sorted row IDs independently of JSON formatting."""
    canonical = json.dumps(partitions, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def prepare_split(data_dir: Path) -> dict:
    """Reproduce the frozen membership from the verified source and write its manifest."""
    dataset = validate_dataset(data_dir)
    data_file = data_dir / "raw" / "ai4i" / CSV_NAME
    frame = pd.read_csv(data_file, usecols=["UDI", *INPUT_COLUMNS, TARGET_COLUMN])
    partitions = make_partition_ids(frame)
    digest = membership_sha256(partitions)
    if digest != FROZEN_MEMBERSHIP_SHA256:
        raise DatasetValidationError(
            "The generated AI4I membership differs from the frozen split. "
            "Use the locked dependencies to reproduce it."
        )

    targets = frame.set_index("UDI")[TARGET_COLUMN]
    manifest = {
        "dataset_sha256": dataset["csv_sha256"],
        "membership_sha256": digest,
        "splitter": "StratifiedGroupKFold",
        "fold_count": FOLD_COUNT,
        "test_seed": TEST_SEED,
        "validation_seed": VALIDATION_SEED,
        "input_group_columns": INPUT_COLUMNS,
        "summary": {
            name: {"rows": len(ids), "failures": int(targets.loc[ids].sum())}
            for name, ids in partitions.items()
        },
        "partitions": partitions,
    }

    processed_dir = data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=processed_dir) as staging:
        path = Path(staging) / MANIFEST_NAME
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        path.replace(processed_dir / MANIFEST_NAME)
    return manifest


def load_partition_rows(data_dir: Path, partition: str) -> pd.DataFrame:
    """Verify the frozen split and materialize only the explicitly requested partition."""
    if partition not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown AI4I partition {partition!r}.")
    dataset = validate_dataset(data_dir)
    path = data_dir / "processed" / MANIFEST_NAME
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        partitions = manifest["partitions"]
        digest = membership_sha256(partitions)
        valid = (
            manifest["dataset_sha256"] == dataset["csv_sha256"]
            and digest == manifest["membership_sha256"] == FROZEN_MEMBERSHIP_SHA256
        )
    except FileNotFoundError as exc:
        raise DatasetValidationError(
            "Run python -m maintai_ml.split before the detailed EDA."
        ) from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise DatasetValidationError("The AI4I split manifest is malformed.") from exc
    if not valid:
        raise DatasetValidationError("The AI4I split manifest does not match the frozen dataset.")

    selected_ids = set(partitions[partition])
    selected_csv = io.StringIO(newline="")
    writer = csv.writer(selected_csv)
    with (data_dir / "raw" / "ai4i" / CSV_NAME).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        writer.writerow(next(rows))
        writer.writerows(row for row in rows if int(row[0]) in selected_ids)
    selected_csv.seek(0)
    return pd.read_csv(selected_csv)


def load_training_rows(data_dir: Path) -> pd.DataFrame:
    """Return only training observations to the EDA notebook."""
    return load_partition_rows(data_dir, "train")


def main() -> int:
    try:
        manifest = prepare_split(Path("data"))
    except (DatasetValidationError, OSError) as exc:
        print(f"AI4I split failed: {exc}", file=sys.stderr)
        return 1

    summary = {key: value for key, value in manifest.items() if key != "partitions"}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
