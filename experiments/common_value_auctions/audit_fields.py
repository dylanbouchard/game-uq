"""Reparse raw responses for the directional rank analysis. Outputs one compact file per model."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from isal import igzip
from prompts import parse
from core import Config


def extract(path):
    cfg = Config.load(Path(__file__).with_name("config.json"))
    decoder = json.JSONDecoder()
    records = {}
    with igzip.open(path, "rb") as rows:
        for line in rows:
            key = line.split(b'"', 4)[3].decode()
            j = int(line.split(b'"sample": ', 1)[1][:1])
            start = line.index(b'"message": ') + 11
            msg = decoder.raw_decode(
                line[start : start + 200000].decode(errors="replace")
            )[0]
            fields = parse(msg["content"], cfg)
            samples = records.setdefault(key, {})
            assert j not in samples
            samples[j] = [
                ("pass" if f["abstain"] else f["value"]) for f in fields.values()
            ]
    assert len(records) == 5200 and all(len(r) == 6 for r in records.values())
    out = Path(sys.argv[1]) / (path.parent.name + ".json")
    with out.open("x") as f:
        json.dump(records, f)
    print(out, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        list(
            pool.map(
                extract,
                Path("results/common_value_auctions/full_v1/models").glob(
                    "*/responses.jsonl.gz"
                ),
            )
        )
