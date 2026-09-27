"""Download raw data and build processed datasets.

    python -m lbf.data.prepare url      # malicious URLs + shift sets
    python -m lbf.data.prepare words    # English words vs generated non-words
    python -m lbf.data.prepare all
"""

from __future__ import annotations

import argparse
import json
import time

from lbf.data import url, words
from lbf.data.splits import verify

BUILDERS = {"url": url.build, "words": words.build}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=[*BUILDERS, "all"])
    parser.add_argument("--seed", type=int, default=None, help="override the split seed (default 42)")
    args = parser.parse_args(argv)

    for name in BUILDERS if args.dataset == "all" else [args.dataset]:
        start = time.time()
        overrides = {} if args.seed is None else {"seed": args.seed}
        manifest = BUILDERS[name](**overrides)
        counts = verify(name)
        print(f"[{name}] built in {time.time() - start:.1f}s; sets are disjoint and checksums match")
        print(json.dumps(counts, indent=2))
        print(json.dumps({k: v for k, v in manifest["stats"].items() if not k.startswith("sources")}, indent=2))


if __name__ == "__main__":
    main()
