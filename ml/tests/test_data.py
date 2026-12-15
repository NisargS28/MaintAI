import io
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from maintai_ml import data

GOOD_ROW = "1,L00001,L,298.1,308.2,1500,42.8,0,0,0,0,0,0,0"
SECOND_ROW = "2,L00002,L,298.10,308.2,1500,42.8,0,1,0,0,0,0,0"


def _csv(*rows: str) -> bytes:
    return (",".join(data.CSV_COLUMNS) + "\n" + "\n".join(rows) + "\n").encode()


def test_summary_counts_typed_duplicates_and_preserves_published_target():
    summary = data.summarize_csv(_csv(GOOD_ROW, SECOND_ROW), expected_rows=2)

    assert summary.row_count == 2
    assert summary.unique_row_ids == 2
    assert summary.missing_cells == 0
    assert summary.class_counts == {"0": 1, "1": 1}
    assert summary.duplicate_input_groups == 1
    assert summary.rows_in_duplicate_input_groups == 2
    assert summary.target_flag_disagreements == 1


@pytest.mark.parametrize(
    ("contents", "expected_rows", "message"),
    [
        (_csv(GOOD_ROW).replace(b"UDI", b"unexpected"), 1, "header"),
        (_csv(GOOD_ROW, GOOD_ROW), 2, "repeated UDI"),
        (_csv(GOOD_ROW.replace(",L,", ",Q,")), 1, "invalid product type"),
        (_csv(GOOD_ROW.replace("298.1", "")), 1, "missing or extra values"),
        (_csv(GOOD_ROW.replace("1500", "slow")), 1, "malformed number"),
        (_csv(GOOD_ROW.replace("42.8", "NaN")), 1, "invalid sensor reading"),
        (_csv(GOOD_ROW[:-1] + "2"), 1, "non-binary label"),
        (_csv(GOOD_ROW), 2, "Expected 2 rows"),
    ],
)
def test_schema_rejects_invalid_csv(contents, expected_rows, message):
    with pytest.raises(data.DatasetValidationError, match=message):
        data.summarize_csv(contents, expected_rows=expected_rows)


@pytest.mark.parametrize(
    ("archive_name", "message"),
    [
        ("other.csv", "ZIP must contain"),
        (data.CSV_NAME, "CSV SHA-256 does not match"),
    ],
)
def test_prepare_rejects_unofficial_zip_without_publishing_files(tmp_path, archive_name, message):
    candidate = io.BytesIO()
    with ZipFile(candidate, "w") as archive:
        archive.writestr(archive_name, _csv(GOOD_ROW))
    archive_path = tmp_path / "candidate.zip"
    archive_path.write_bytes(candidate.getvalue())
    data_dir = tmp_path / "data"

    with pytest.raises(data.DatasetValidationError, match=message):
        data.prepare_dataset(data_dir, archive_path=archive_path)

    assert not data_dir.exists()


def test_download_failure_points_to_the_manual_archive_option(tmp_path, monkeypatch):
    def blocked(*args, **kwargs):
        raise OSError("network unavailable")

    monkeypatch.setattr(data, "urlopen", blocked)

    with pytest.raises(data.DatasetValidationError, match="prepare --archive PATH"):
        data.prepare_dataset(tmp_path / "data")


@pytest.fixture
def official_archive():
    path = Path(__file__).resolve().parents[2] / "data" / "raw" / "ai4i" / data.ARCHIVE_NAME
    if not path.is_file():
        pytest.skip("Run the prepare command to make the official AI4I archive available.")
    return path


def test_official_archive_round_trip_is_offline(tmp_path, official_archive, monkeypatch):
    def unexpected_download(*args, **kwargs):
        pytest.fail("Preparing from a local ZIP or reusing a verified bundle must work offline.")

    monkeypatch.setattr(data, "urlopen", unexpected_download)
    data_dir = tmp_path / "data"
    report = data.prepare_dataset(data_dir, archive_path=official_archive)
    summary_file = data_dir / "processed" / data.SUMMARY_NAME
    saved_summary = summary_file.read_bytes()

    assert report["row_count"] == 10_000
    assert report["class_counts"] == {"0": 9_661, "1": 339}
    assert report["csv_sha256"] == data.OFFICIAL_CSV_SHA256
    assert report["columns"] == data.CSV_COLUMNS
    assert report["unique_row_ids"] == report["row_count"]
    assert json.loads(saved_summary)["archive_sha256"] == report["archive_sha256"]
    assert data.validate_dataset(data_dir) == report
    assert data.prepare_dataset(data_dir) == report
    assert summary_file.read_bytes() == saved_summary

    stored_archive = data_dir / "raw" / "ai4i" / data.ARCHIVE_NAME
    stored_csv = stored_archive.with_name(data.CSV_NAME)
    assert stored_archive.read_bytes() == official_archive.read_bytes()
    with ZipFile(official_archive) as archive:
        assert stored_csv.read_bytes() == archive.read(data.CSV_NAME)

    stored_csv.write_bytes(stored_csv.read_bytes() + b"\n")
    with pytest.raises(data.DatasetValidationError, match="CSV SHA-256"):
        data.validate_dataset(data_dir)
