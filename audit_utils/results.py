"""CSV storage for training results and checkpoint diagnostics."""
import csv
import os
from tempfile import NamedTemporaryFile


def ensure_dir(path):
    if path:
        os.makedirs(path, exist_ok=True)


def append_csv(path, row, fieldnames=None):
    ensure_dir(os.path.dirname(path))
    if fieldnames is None:
        fieldnames = list(row.keys())
    write_header = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        if write_header:
            w.writeheader()
        w.writerow(row)


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def keep_records(path, predicate):
    """Atomically remove incomplete runs from a single-writer result stream."""
    if not os.path.exists(path):
        return
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    keep = [row for row in rows if predicate(row)]
    if len(keep) == len(rows):
        return
    with NamedTemporaryFile("w", dir=os.path.dirname(path), delete=False,
                            newline="", encoding="utf-8") as dest:
        writer = csv.DictWriter(dest, fieldnames=fields)
        writer.writeheader()
        writer.writerows(keep)
    os.replace(dest.name, path)
