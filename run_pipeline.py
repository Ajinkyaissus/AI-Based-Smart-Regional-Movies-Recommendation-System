#!/usr/bin/env python3
"""Unified MLOps & DevOps CLI for CineMatch.
Provides quick commands for local development, CI checks, training, and deployment.
"""

import sys
import subprocess
import argparse
from mlops.config import BASE_DIR


def run_command(cmd, desc):
    print("\n==================================================")
    print(f" >>> {desc}")
    print(f" Command: {' '.join(cmd)}")
    print("==================================================")
    res = subprocess.run(cmd, cwd=BASE_DIR)
    if res.returncode != 0:
        print(f"\n[FAIL] Step failed with exit code {res.returncode}")
        return False
    print(f"[OK] {desc} passed successfully.")
    return True


def cmd_lint():
    return run_command([sys.executable, "-m", "flake8", "mlops", "tests"], "Flake8 Code Quality & Linting")


def cmd_test():
    return run_command([sys.executable, "-m", "pytest", "tests/"], "Pytest Unit & Integration Suite")


def cmd_validate_data():
    script = (
        "import pandas as pd;"
        "from mlops.data_validation import validate_dataframe;"
        "from mlops.dataset_generator import ensure_seed_dataset_file;"
        "from mlops.config import DATA_DIR;"
        "csv = DATA_DIR / 'sample_movies.csv';"
        "ensure_seed_dataset_file(csv);"
        "df = pd.read_csv(csv);"
        "valid, report = validate_dataframe(df);"
        "print('Validation report:', report);"
        "raise SystemExit(0 if valid else 1)"
    )
    return run_command([sys.executable, "-c", script], "Dataset Schema Validation")


def cmd_train(version=None, source="auto", strict=False):
    cmd = [sys.executable, "-m", "mlops.pipeline", "--source", source]
    if version:
        cmd.extend(["--version", version])
    if strict:
        cmd.append("--strict")
    return run_command(cmd, "ML Continuous Training Pipeline")


def cmd_evaluate(strict=False):
    cmd = [sys.executable, "-m", "mlops.evaluate"]
    if strict:
        cmd.append("--strict")
    return run_command(cmd, "Model Quality Gate & Evaluation")


def cmd_full_cycle():
    print("\nStarting Full-Cycle MLOps & DevOps Local Verification Pipeline...\n")
    steps = [
        ("Linting", cmd_lint),
        ("Data Validation", cmd_validate_data),
        ("Unit & Integration Tests", cmd_test),
        ("Model Training", lambda: cmd_train(version="verify_cycle", source="seed", strict=True)),
        ("Model Evaluation Gate", lambda: cmd_evaluate(strict=True)),
    ]
    for name, func in steps:
        if not func():
            print(f"\nPipeline failed during: {name}")
            sys.exit(1)
    print("\n==================================================")
    print(" ALL PIPELINE GATES PASSED! READY FOR PRODUCTION ")
    print("==================================================")


def main():
    parser = argparse.ArgumentParser(description="CineMatch MLOps & DevOps CLI")
    subparsers = parser.add_subparsers(dest="command", help="Pipeline action to perform")

    subparsers.add_parser("lint", help="Run flake8 code linter")
    subparsers.add_parser("test", help="Run pytest test suite")
    subparsers.add_parser("validate-data", help="Validate movie dataset schema")

    train_p = subparsers.add_parser("train", help="Run ML training pipeline")
    train_p.add_argument("--version", type=str, default=None)
    train_p.add_argument("--source", type=str, default="auto", choices=["auto", "csv", "seed", "tmdb"])
    train_p.add_argument("--strict", action="store_true")

    eval_p = subparsers.add_parser("evaluate", help="Evaluate latest model against quality gate")
    eval_p.add_argument("--strict", action="store_true")

    subparsers.add_parser("full-cycle", help="Execute full lint, test, train, and evaluate pipeline")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    if args.command == "lint":
        sys.exit(0 if cmd_lint() else 1)
    elif args.command == "test":
        sys.exit(0 if cmd_test() else 1)
    elif args.command == "validate-data":
        sys.exit(0 if cmd_validate_data() else 1)
    elif args.command == "train":
        sys.exit(0 if cmd_train(args.version, args.source, args.strict) else 1)
    elif args.command == "evaluate":
        sys.exit(0 if cmd_evaluate(args.strict) else 1)
    elif args.command == "full-cycle":
        cmd_full_cycle()


if __name__ == "__main__":
    main()
