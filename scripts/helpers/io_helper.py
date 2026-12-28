"""Read/write ordinary evidence files and compute content identities."""

import csv
import hashlib
import json

from .path_helper import LAB_ROOT


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _label(path):
    return str(path.relative_to(LAB_ROOT) if path.is_relative_to(LAB_ROOT) else path)


def _entry(path, name):
    return {"path": name, "size_bytes": path.stat().st_size, "sha256": _sha256(path)}
