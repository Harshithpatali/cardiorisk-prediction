"""Command-line entry point."""
import argparse
import json
from .data import load_framingham
from .modeling import train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(prog="cardiorisk")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="train and evaluate the Framingham baseline")
    train.add_argument("--data", required=True, help="path to framingham.csv")
    train.add_argument("--output", default="artifacts/model")
    args = parser.parse_args()
    if args.command == "train":
        result = train_and_evaluate(load_framingham(args.data), args.output)
        print(json.dumps({"holdout": result["holdout"], "development_cv": result["development_cv"]}, indent=2))


if __name__ == "__main__":
    main()
