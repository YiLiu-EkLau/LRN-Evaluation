"""Fetch or verify the upstream graph bytes consumed by the LRN-Evaluation runners."""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

MANIFEST = Path(__file__).with_name("benchmark_sources.json")
DEFAULT_CACHE = Path("datasets/benchmarks")
DATASETS = ("roman-empire", "amazon-ratings", "questions", "tolokers", "minesweeper", "texas")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def acquire(entry, path, fetch):
    expected = entry["sha256"]
    if path.is_file():
        if path.stat().st_size == entry["bytes"] and sha256(path) == expected:
            return
        raise ValueError(f"{path}: checksum mismatch; move the conflicting file before retrying")
    if not fetch:
        raise FileNotFoundError(f"{path}: missing")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as dest:
            temp_path = Path(dest.name)
            req = Request(entry["url"], headers={"User-Agent": "LRN-Evaluation/1.0"})
            with urlopen(req, timeout=120) as response:
                shutil.copyfileobj(response, dest)
        if temp_path.stat().st_size != entry["bytes"] or sha256(temp_path) != expected:
            raise ValueError(f"Checksum failed after download of {entry['url']}")
        os.replace(temp_path, path)
    finally:
        if temp_path:
            temp_path.unlink(missing_ok=True)


def _sources():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]


def _load_pyg_split(name, root, split):
    from torch_geometric.datasets import HeterophilousGraphDataset
    aliases = {
        "roman-empire": "roman_empire", "amazon-ratings": "amazon_ratings",
        "minesweeper": "minesweeper", "tolokers": "tolokers", "questions": "questions",
    }
    if name not in aliases:
        raise ValueError(f"unsupported upstream audit dataset: {name}")
    dataset = HeterophilousGraphDataset(
        root=os.path.join(root, aliases[name]), name=aliases[name])
    data = dataset[0]
    if data.train_mask.dim() == 2:
        column = split % data.train_mask.size(1)
        data.train_mask = data.train_mask[:, column]
        data.val_mask = data.val_mask[:, column]
        data.test_mask = data.test_mask[:, column]
    return data


def load_benchmark(name, *, split=0, root=DEFAULT_CACHE):
    """Fetch a paper benchmark and return a PyG Data with one official set of masks.

    A split is an integer from 0 to 9. The cache uses the same layout as the
    paper training scripts. The original graph and masks are verified by SHA-256.
    """
    import operator

    name = name.lower().replace("_", "-")
    if name not in DATASETS[:-1]:
        raise ValueError(f"Choose one of {DATASETS[:-1]}.")
    split = operator.index(split)
    if not 0 <= split < 10:
        raise ValueError("The official split index must be between 0 and 9.")
    entry = next(item for item in _sources() if item["dataset"] == name)
    root = Path(root)
    acquire(entry, root / Path(entry["path"]).relative_to("benchmarks"), fetch=True)
    graph = _load_pyg_split(name, root, split)
    graph.lrn_metric = "accuracy" if name in ("roman-empire", "amazon-ratings") else "roc_auc"
    return graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "fetch"))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, help="Defaults to the five DNSD benchmarks; select texas for the directed transfer")
    parser.add_argument("--dsnn-root", type=Path, help="Install or check Texas inside the official DSNN checkout")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_CACHE,
                        help="Graph cache passed to the DNSD audit")
    args = parser.parse_args()
    entries = _sources()
    failures = []
    for entry in entries:
        if args.datasets and entry["dataset"] not in args.datasets:
            continue
        if not args.datasets and entry["dataset"] == "texas":
            continue
        if entry["dataset"] == "texas":
            dest = (args.dsnn_root or Path("datasets/texas-official")) / entry["source_path"]
        else:
            dest = args.data_root / Path(entry["path"]).relative_to("benchmarks")
        try:
            acquire(entry, dest, args.action == "fetch")
            print(f"OK  {dest}")
        except (OSError, ValueError) as exc:
            failures.append(f"{entry['dataset']}: {exc}")
    if failures:
        sys.exit("\n".join(failures))


if __name__ == "__main__":
    main()

