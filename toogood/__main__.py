"""Command line for the checker. Exit code 1 means it found a fault."""

import argparse
import sys

import pandas as pd

from .check import FAULT, check


def read(path):
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def main():
    parser = argparse.ArgumentParser(prog="toogood", description="Check a train/test split for faults that inflate scores.")
    parser.add_argument("train", help="training rows, as .csv or .parquet")
    parser.add_argument("test", help="test rows, with the same columns")
    parser.add_argument("--target", required=True, help="the column to predict")
    parser.add_argument("--group", help="the column that names the person, machine or place")
    parser.add_argument("--time", help="the column that holds the date")
    options = parser.parse_args()
    try:
        findings = check(read(options.train), read(options.test), options.target, options.group, options.time)
    except (ValueError, OSError) as problem:
        parser.error(str(problem))
    for finding in findings:
        print(f"{finding.level.upper():8} {finding.check}: {finding.message}")
    sys.exit(any(finding.level == FAULT for finding in findings))


if __name__ == "__main__":
    main()
