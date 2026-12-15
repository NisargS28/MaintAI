import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from maintai_ml.data import INPUT_COLUMNS, TARGET_COLUMN, DatasetValidationError
from maintai_ml.split import (
    FROZEN_MEMBERSHIP_SHA256,
    MANIFEST_NAME,
    load_training_rows,
    make_partition_ids,
    prepare_split,
)


def test_duplicate_inputs_stay_together_even_when_their_labels_differ():
    frame = pd.DataFrame(
        [
            (2 * group + copy + 1, "L", 298.1, 308.2, 1500 + group, 42.8, 0, label)
            for group in range(50)
            for copy, label in enumerate((0, 1))
        ],
        columns=("UDI", *INPUT_COLUMNS, TARGET_COLUMN),
    )

    partitions = make_partition_ids(frame)

    assert make_partition_ids(frame.sample(frac=1, random_state=7)) == partitions
    all_ids = [uid for ids in partitions.values() for uid in ids]
    assert sorted(all_ids) == frame["UDI"].tolist()
    for ids in partitions.values():
        assert set(frame.loc[frame["UDI"].isin(ids), TARGET_COLUMN]) == {0, 1}
        assert all((uid + 1 if uid % 2 else uid - 1) in ids for uid in ids)


def test_official_split_reproduces_membership_and_eda_rejects_a_modified_split(tmp_path):
    source = Path(__file__).resolve().parents[2] / "data" / "raw" / "ai4i"
    if not source.is_dir():
        pytest.skip("Run the prepare command to make the official AI4I dataset available.")
    shutil.copytree(source, tmp_path / "raw" / "ai4i")

    manifest = prepare_split(tmp_path)
    assert manifest["membership_sha256"] == FROZEN_MEMBERSHIP_SHA256
    assert manifest["summary"] == {
        "train": {"rows": 6400, "failures": 217},
        "validation": {"rows": 1600, "failures": 54},
        "test": {"rows": 2000, "failures": 68},
    }
    assert prepare_split(tmp_path) == manifest
    assert sorted(load_training_rows(tmp_path)["UDI"]) == manifest["partitions"]["train"]

    partitions = manifest["partitions"]
    partitions["train"][0], partitions["test"][0] = partitions["test"][0], partitions["train"][0]
    (tmp_path / "processed" / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="frozen dataset"):
        load_training_rows(tmp_path)
