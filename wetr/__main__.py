"""Run single-clip prediction or the official test sets."""

import argparse
import json
from pathlib import Path

import yaml

from .datasets import EXPECTED, LABELS, load_test
from .evaluate import evaluate_tests
from .model import load_model, predict


def main():
    parser = argparse.ArgumentParser(
        description="ICML 2026 WETR with frozen InternVL3.5-4B"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("predict", help="Predict one video and transcript")
    one.add_argument("--video", type=Path, required=True)
    one.add_argument("--caption", required=True)
    one.add_argument("--task", choices=(*LABELS, "ch_sims_binary"), default="mer23")
    test = sub.add_parser("evaluate", help="Evaluate an official test set with resume")
    test.add_argument("--config", type=Path, required=True)
    test.add_argument("--dataset", choices=tuple(LABELS), required=True)
    test.add_argument("--fold", type=int, help="Run one official MAFW test fold")
    test.add_argument("--output", type=Path, default=Path("outputs"))
    test.add_argument(
        "--check-data",
        action="store_true",
        help="Validate selected splits without loading a model",
    )
    for command in (one, test):
        command.add_argument(
            "--model", type=Path, help="Local OpenGVLab InternVL3.5-4B snapshot"
        )
        command.add_argument("--device", default="cuda:0")
        command.add_argument(
            "--eager-vision",
            action="store_true",
            help="Disable optional FlashAttention in the vision tower",
        )
    args = parser.parse_args()
    if args.command == "predict":
        if args.model is None:
            parser.error("--model is required for prediction")
        labels = (
            ("negative", "positive")
            if args.task == "ch_sims_binary"
            else LABELS[args.task]
        )
        print(
            json.dumps(
                predict(
                    *load_model(args.model, args.device, not args.eager_vision),
                    args.video,
                    args.caption,
                    labels
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    config = yaml.safe_load(args.config.read_text())
    folds = tuple(EXPECTED[args.dataset]) if args.fold is None else (args.fold,)
    paths = {
        key: str(args.config.parent / Path(val).expanduser())
        for key, val in config[args.dataset].items()
    }
    if args.check_data:
        print(
            json.dumps(
                {fold: len(load_test(args.dataset, paths, fold)) for fold in folds}
            )
        )
        return
    if args.model is None:
        parser.error("--model is required for inference")
    print(
        json.dumps(
            evaluate_tests(
                args.dataset,
                paths,
                folds,
                args.model,
                args.device,
                not args.eager_vision,
                args.output,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
