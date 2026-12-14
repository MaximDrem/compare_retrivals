from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from retrieval_eval.config import load_config
from retrieval_eval.provenance import capture_llama_runtime
from retrieval_eval.runner import PRIMARY_FULL_SYSTEM_NAMES, run_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--systems", default=",".join(PRIMARY_FULL_SYSTEM_NAMES))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--base-seed", type=int, choices=(0, 1, 2))
    parser.add_argument("--run-id")
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config, raw_config = load_config(args.config)
    if args.base_seed is not None:
        config = config.model_copy(update={"base_seed": args.base_seed})
        raw_values = yaml.safe_load(raw_config)
        raw_values["base_seed"] = args.base_seed
        raw_config = yaml.safe_dump(raw_values, allow_unicode=True, sort_keys=False).encode(
            "utf-8"
        )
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
        runtime_metadata={"llama_cpp": capture_llama_runtime(config.query2doc_endpoint)},
        progress=not args.no_progress,
    )
    metrics = json.loads((destination / "metrics.json").read_text(encoding="utf-8"))
    print(json.dumps({"run_dir": str(destination), "metrics": metrics}, ensure_ascii=False))


if __name__ == "__main__":
    main()
