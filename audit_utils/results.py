"""CSV storage for training results and checkpoint diagnostics."""
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def model_source_digest(directory):
    return hashlib.sha256((Path(directory) / "models.py").read_bytes()).hexdigest()


def check_protocol(path, settings, existing_outputs, *, jobs=None):
    """Bind a single-writer run directory to its settings before reusing any results.

    Work queues can grow between runs. Training and measurement settings must match.
    """
    path = Path(path)
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        previous_jobs = previous.pop("jobs", [])
        if previous != settings:
            changed = sorted(k for k in previous.keys() | settings.keys()
                             if previous.get(k) != settings.get(k))
            raise ValueError(f"Run settings differ in {path} ({', '.join(changed)}). "
                             "Use a new output path for the changed protocol.")
        if jobs is None:
            return
        known = {json.dumps(job, sort_keys=True) for job in previous_jobs}
        additions = [job for job in jobs if json.dumps(job, sort_keys=True) not in known]
        if not additions:
            return
        jobs = previous_jobs + additions
    elif any(Path(p).is_file() for p in existing_outputs):
        raise ValueError(f"Existing results have no matching {path.name}. "
                         "Use a new output path to record the run settings.")

    manifest = dict(settings)
    if jobs is not None:
        manifest["jobs"] = jobs
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(f.name, path)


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
