"""Download original IDX archives and record their provenance."""
import gzip
import hashlib
import json
import struct
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).parent / "datasets"
ORIGINS = {
    "MNIST": "https://storage.googleapis.com/cvdf-datasets/mnist",
    "Fashion-MNIST": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion",
    "KMNIST": "https://codh.rois.ac.jp/kmnist/dataset/kmnist",
}


def main():
    records = []
    for dataset, url in ORIGINS.items():
        directory = ROOT / dataset
        directory.mkdir(parents=True, exist_ok=True)
        for split, size in [("train", 60000), ("t10k", 10000)]:
            for kind, magic, expected_bytes in [
                ("images-idx3", 2051, 16 + size * 784), ("labels-idx1", 2049, 8 + size)
            ]:
                name = f"{split}-{kind}-ubyte.gz"
                path = directory / name
                source = f"{url}/{name}"
                if not path.exists():
                    part = path.with_suffix(".part")
                    urlretrieve(source, part)
                    part.replace(path)
                compressed = path.read_bytes()
                raw = gzip.decompress(compressed)
                if (struct.unpack_from(">II", raw) != (magic, size)
                        or len(raw) != expected_bytes):
                    raise ValueError(f"Invalid IDX archive: {path}")
                records.append(dict(dataset=dataset, file=name, url=source, images=size,
                                    bytes=len(compressed), sha256=hashlib.sha256(compressed).hexdigest()))
    (ROOT / "sources.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
