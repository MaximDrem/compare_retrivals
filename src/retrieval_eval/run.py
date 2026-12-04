from __future__ import annotations

import argparse
import json
from pathlib import Path

from retrieval_eval.config import load_config
from retrieval_eval.runner import SYSTEM_NAMES, run_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--systems", default=",".join(SYSTEM_NAMES))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--run-id")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config, raw_config = load_config(args.config)
    systems = [value.strip() for value in args.systems.split(",") if value.strip()]
    if args.run_id and (Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}):
        raise ValueError("run-id must be a single directory name")
    run_dir = config.output_dir / args.run_id if args.run_id else None
    destination = run_evaluation(
        config,
        system_names=systems,
        limit=args.limit,
        run_dir=run_dir,
        raw_config=raw_config,
    )
    metrics = json.loads((destination / "metrics.json").read_text(encoding="utf-8"))
    print(json.dumps({"run_dir": str(destination), "metrics": metrics}, ensure_ascii=False))


if __name__ == "__main__":
    main()
