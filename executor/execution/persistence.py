"""Persist execution logs without discarding completed results."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from uuid import uuid4

def save_execution_log(
    result: dict,
    output_dir: str | Path,
    request_id: str,
    filename: str | None = None,
) -> None:
    """Save through a temporary file; preserve the result on save failure."""
    temporary_path = None

    result.pop("saved_to", None)
    result.pop("save_error", None)

    try:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)

        safe_id = (
            re.sub(r"[^A-Za-z0-9_.-]+", "_", str(request_id))
            or "execution"
        )

        log_id = uuid4().hex
        if filename is None:
            target = path / f"{safe_id}-{log_id}.json"
        else:
            if (
                not filename
                or filename in (".", "..")
                or "/" in filename
                or "\\" in filename
                or not filename.endswith(".json")
            ):
                raise ValueError("filename must be a plain JSON filename.")

            target = path / filename

        result["log_id"] = log_id
        result["saved_to"] = str(target)

        payload = json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path,
            prefix=f".{safe_id}-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temporary_path, target)
        temporary_path = None

    except Exception as exc:
        result.pop("saved_to", None)
        result["save_error"] = (
            f"{type(exc).__name__}: {exc}"
        )

    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass

