import csv
from pathlib import Path
import re
from .medication_audit import AuditInputError


def _csv_read_error(prefix, error_type, stage, complete_records, reader, os_errno=None):
    physical_lines = reader.line_num if reader is not None else 0
    details = (
        f"error_type={error_type}; stage={stage}; complete_records={complete_records}; "
        f"physical_lines={physical_lines}"
    )
    if error_type == "io_error":
        details += f"; os_errno={os_errno if type(os_errno) is int else 'unknown'}"
    return AuditInputError(f"{prefix} [{details}]")


def _open_rows(path, required, delimiter, encoding, decode_errors="strict"):
    """Yield CSV records; report fixed error classes and observed counters only.

    Text decoding can read ahead and quoted records can span physical lines.
    Counters therefore describe progress, not an exact location of bad content.
    """
    reader, stage, complete_records = None, "opening", 0
    if not isinstance(decode_errors, str) or decode_errors not in {"strict", "surrogateescape"}:
        raise _csv_read_error(
            "History CSV reader configuration is invalid; no input values logged.",
            "reader_configuration_error",
            stage,
            complete_records,
            reader,
        )
    try:
        with Path(path).open("r", encoding=encoding, errors=decode_errors, newline="") as handle:
            stage = "header"
            reader = csv.reader(handle, delimiter=delimiter, strict=True)
            header = next(reader, None)
            if header and any(re.search("[\ud800-\udfff]", value) for value in header):
                raise _csv_read_error(
                    "History CSV header contains undecodable bytes; no input values logged.",
                    "header_decode_error",
                    stage,
                    complete_records,
                    reader,
                )
            columns = (
                [value.strip().lstrip("\ufeff").strip().upper() for value in header] if header else []
            )
            if (
                not columns
                or any(not value for value in columns)
                or len(columns) != len(set(columns))
                or not set(required) <= set(columns)
            ):
                raise _csv_read_error(
                    "History input has missing or duplicate required columns.",
                    "header_columns_error",
                    stage,
                    complete_records,
                    reader,
                )
            yield columns
            stage = "data"
            for values in reader:
                if len(values) != len(columns):
                    raise _csv_read_error(
                        "History CSV column-count mismatch; no cell values logged.",
                        "column_count_mismatch",
                        stage,
                        complete_records,
                        reader,
                    )
                complete_records += 1
                yield values
    except AuditInputError:
        raise
    except (OSError, UnicodeError, csv.Error, LookupError, TypeError, ValueError) as error:
        if isinstance(error, UnicodeDecodeError):
            error_type = "unicode_decode_error"
        elif isinstance(error, UnicodeError):
            error_type = "unicode_error"
        elif isinstance(error, csv.Error):
            error_type = (
                "csv_field_limit_error"
                if str(error).startswith("field larger than field limit")
                else "csv_syntax_error"
            )
        elif isinstance(error, OSError):
            error_type = "io_error"
        elif isinstance(error, LookupError):
            error_type = "encoding_configuration_error"
        else:
            error_type = "reader_configuration_error"
        raise _csv_read_error(
            "History CSV could not be read; no input values logged.",
            error_type,
            stage,
            complete_records,
            reader,
            getattr(error, "errno", None),
        ) from None
