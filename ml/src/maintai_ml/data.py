"""Acquire and validate the original UCI AI4I 2020 dataset."""

import argparse
import csv
import hashlib
import io
import json
import math
import sys
import zlib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

SOURCE_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)
DATASET_DOI = "10.24432/C5HS5C"
DATASET_LICENSE = "CC-BY-4.0"
ARCHIVE_NAME = "ai4i2020.zip"
CSV_NAME = "ai4i2020.csv"
MANIFEST_NAME = "manifest.json"
SUMMARY_NAME = "ai4i-summary.json"
OFFICIAL_CSV_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
EXPECTED_ROWS = 10_000
MAX_FILE_BYTES = 4 * 1024 * 1024

INPUT_COLUMNS = (
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)
TARGET_COLUMN = "Machine failure"
FAILURE_FLAG_COLUMNS = ("TWF", "HDF", "PWF", "OSF", "RNF")
CSV_COLUMNS = ("UDI", "Product ID", *INPUT_COLUMNS, TARGET_COLUMN, *FAILURE_FLAG_COLUMNS)


class DatasetValidationError(ValueError):
    """The input is not an intact copy of the expected AI4I dataset."""


@dataclass(frozen=True)
class DatasetSummary:
    row_count: int
    columns: tuple[str, ...]
    missing_cells: int
    unique_row_ids: int
    class_counts: dict[str, int]
    duplicate_input_groups: int
    rows_in_duplicate_input_groups: int
    target_flag_disagreements: int


def summarize_csv(raw_csv: bytes, *, expected_rows: int = EXPECTED_ROWS) -> DatasetSummary:
    """Validate the raw schema and summarize source labels without changing any rows."""
    seen_ids: set[int] = set()
    classes = {"0": 0, "1": 0}
    inputs: Counter[tuple[str, float, float, int, float, int]] = Counter()
    disagreements = 0

    try:
        stream = io.StringIO(raw_csv.decode("utf-8-sig"), newline="")
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader, ())) != CSV_COLUMNS:
            raise DatasetValidationError("CSV header does not match the official AI4I schema.")

        for line, row in enumerate(reader, start=2):
            if len(row) != len(CSV_COLUMNS) or any(not value.strip() for value in row):
                raise DatasetValidationError(f"CSV line {line} has missing or extra values.")

            uid_text, _, product_type, air, process, rpm, torque, wear, target, *flags = row
            try:
                uid = int(uid_text)
                air_temperature = float(air)
                process_temperature = float(process)
                rotational_speed = int(rpm)
                torque_value = float(torque)
                tool_wear = int(wear)
            except ValueError as exc:
                raise DatasetValidationError(f"CSV line {line} has a malformed number.") from exc

            if not 1 <= uid <= expected_rows or uid in seen_ids:
                raise DatasetValidationError(f"CSV line {line} has an invalid or repeated UDI.")
            if product_type not in {"L", "M", "H"}:
                raise DatasetValidationError(f"CSV line {line} has an invalid product type.")
            if target not in classes or any(flag not in classes for flag in flags):
                raise DatasetValidationError(f"CSV line {line} has a non-binary label.")
            temperatures_and_torque = (air_temperature, process_temperature, torque_value)
            if (
                not all(math.isfinite(value) for value in temperatures_and_torque)
                or min(air_temperature, process_temperature, rotational_speed) <= 0
                or min(torque_value, tool_wear) < 0
            ):
                raise DatasetValidationError(f"CSV line {line} has an invalid sensor reading.")

            seen_ids.add(uid)
            classes[target] += 1
            inputs[
                (
                    product_type,
                    air_temperature,
                    process_temperature,
                    rotational_speed,
                    torque_value,
                    tool_wear,
                )
            ] += 1
            disagreements += (target == "1") != ("1" in flags)
    except (UnicodeDecodeError, csv.Error) as exc:
        raise DatasetValidationError("CSV must be well-formed UTF-8 text.") from exc

    row_count = len(seen_ids)
    if row_count != expected_rows:
        raise DatasetValidationError(f"Expected {expected_rows:,} rows, found {row_count:,}.")

    duplicates = [count for count in inputs.values() if count > 1]
    return DatasetSummary(
        row_count=row_count,
        columns=CSV_COLUMNS,
        missing_cells=0,
        unique_row_ids=row_count,
        class_counts=classes,
        duplicate_input_groups=len(duplicates),
        rows_in_duplicate_input_groups=sum(duplicates),
        target_flag_disagreements=disagreements,
    )


def _read_limited(stream: io.BufferedIOBase) -> bytes:
    contents = stream.read(MAX_FILE_BYTES + 1)
    if len(contents) > MAX_FILE_BYTES:
        raise DatasetValidationError("Dataset file exceeds the 4 MiB size limit.")
    return contents


def _read_file(path: Path) -> bytes:
    with path.open("rb") as stream:
        return _read_limited(stream)


def _extract_csv(archive_bytes: bytes) -> bytes:
    try:
        with ZipFile(io.BytesIO(archive_bytes)) as archive:
            members = [member for member in archive.infolist() if member.filename == CSV_NAME]
            if len(members) != 1 or members[0].file_size > MAX_FILE_BYTES:
                raise DatasetValidationError(f"ZIP must contain one intact {CSV_NAME} file.")
            with archive.open(members[0]) as stream:
                return _read_limited(stream)
    except (BadZipFile, EOFError, RuntimeError, zlib.error) as exc:
        raise DatasetValidationError("Could not read the official AI4I ZIP.") from exc


def _manifest(archive_bytes: bytes, raw_csv: bytes) -> dict[str, str]:
    csv_checksum = hashlib.sha256(raw_csv).hexdigest()
    if csv_checksum != OFFICIAL_CSV_SHA256:
        raise DatasetValidationError(
            "CSV SHA-256 does not match the pinned official AI4I dataset. "
            f"Expected {OFFICIAL_CSV_SHA256}, got {csv_checksum}."
        )
    return {
        "source_url": SOURCE_URL,
        "doi": DATASET_DOI,
        "license": DATASET_LICENSE,
        "archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
        "csv_sha256": csv_checksum,
    }


def _json_text(payload: dict) -> str:
    return json.dumps(payload, indent=2) + "\n"


def validate_dataset(data_dir: Path) -> dict:
    """Verify the saved archive, original CSV, provenance, and schema without network access."""
    raw_dir = data_dir / "raw" / "ai4i"
    archive_bytes = _read_file(raw_dir / ARCHIVE_NAME)
    raw_csv = _read_file(raw_dir / CSV_NAME)
    manifest = _manifest(archive_bytes, raw_csv)
    try:
        saved_manifest = json.loads((raw_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DatasetValidationError("Saved AI4I manifest is not valid JSON.") from exc

    if saved_manifest != manifest:
        raise DatasetValidationError("Saved AI4I manifest does not match the source files.")
    if _extract_csv(archive_bytes) != raw_csv:
        raise DatasetValidationError("Saved archive and original CSV contain different data.")

    return {**manifest, **asdict(summarize_csv(raw_csv))}


def prepare_dataset(data_dir: Path, *, archive_path: Path | None = None) -> dict:
    """Acquire the official ZIP or reuse a verified copy, then save the validation summary."""
    raw_dir = data_dir / "raw" / "ai4i"
    if raw_dir.exists():
        report = validate_dataset(data_dir)
        if archive_path is not None:
            archive_bytes = _read_file(archive_path)
            _manifest(archive_bytes, _extract_csv(archive_bytes))
    else:
        if archive_path is None:
            try:
                with urlopen(SOURCE_URL, timeout=30) as response:
                    archive_bytes = _read_limited(response)
            except OSError as exc:
                raise DatasetValidationError(
                    f"Could not download the official AI4I ZIP ({exc}). "
                    "Download it from the UCI dataset page and run prepare --archive PATH."
                ) from exc
        else:
            archive_bytes = _read_file(archive_path)

        raw_csv = _extract_csv(archive_bytes)
        manifest = _manifest(archive_bytes, raw_csv)
        report = {**manifest, **asdict(summarize_csv(raw_csv))}
        raw_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=raw_dir.parent) as staging:
            snapshot = Path(staging) / "ai4i"
            snapshot.mkdir()
            (snapshot / ARCHIVE_NAME).write_bytes(archive_bytes)
            (snapshot / CSV_NAME).write_bytes(raw_csv)
            (snapshot / MANIFEST_NAME).write_text(_json_text(manifest), encoding="utf-8")
            try:
                snapshot.rename(raw_dir)
            except OSError:
                if not raw_dir.exists():
                    raise
                report = validate_dataset(data_dir)

    processed_dir = data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=processed_dir) as staging:
        summary_file = Path(staging) / SUMMARY_NAME
        summary_file.write_text(_json_text(report), encoding="utf-8")
        summary_file.replace(processed_dir / SUMMARY_NAME)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    prepare = subcommands.add_parser("prepare", help="Acquire, validate, and summarize AI4I.")
    prepare.add_argument("--archive", type=Path, help="Path to a locally downloaded official ZIP.")
    subcommands.add_parser("validate", help="Validate the saved dataset offline.")
    args = parser.parse_args()
    data_dir = Path("data")

    try:
        if args.command == "prepare":
            report = prepare_dataset(data_dir, archive_path=args.archive)
        else:
            report = validate_dataset(data_dir)
    except (DatasetValidationError, OSError) as exc:
        print(f"AI4I validation failed: {exc}", file=sys.stderr)
        return 1

    print(_json_text(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
