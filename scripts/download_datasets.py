#!/usr/bin/env python3
"""Pre-download MS MARCO, Natural Questions, and TriviaQA to local HF cache.

Run this once before experiments to avoid network latency during evaluation.
Data is stored in ~/.cache/huggingface/datasets (the default HF cache).

Usage:
    python -m scripts.download_datasets
    # or
    python scripts/download_datasets.py [--dataset msmarco|nq|triviaqa|all]
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

log = logging.getLogger(__name__)


def download_msmarco() -> None:
    from datasets import load_dataset

    log.info("Downloading MS MARCO v2.1 validation ...")
    t0 = time.time()
    ds = load_dataset("microsoft/ms_marco", "v2.1", split="validation")
    log.info("MS MARCO validation: %d rows  (%.1fs)", len(ds), time.time() - t0)

    log.info("Downloading MS MARCO v2.1 train (large – may take a while) ...")
    t0 = time.time()
    ds_train = load_dataset("microsoft/ms_marco", "v2.1", split="train")
    log.info("MS MARCO train: %d rows  (%.1fs)", len(ds_train), time.time() - t0)


def download_triviaqa() -> None:
    from datasets import load_dataset

    for split in ("validation", "train"):
        log.info("Downloading TriviaQA rc %s ...", split)
        t0 = time.time()
        ds = load_dataset("mandarjoshi/trivia_qa", "rc", split=split)
        log.info("TriviaQA rc %s: %d rows  (%.1fs)", split, len(ds), time.time() - t0)


def download_nq() -> None:
    from datasets import load_dataset

    log.info("Downloading Natural Questions validation ...")
    t0 = time.time()
    ds = load_dataset("google-research-datasets/natural_questions", split="validation")
    log.info("NQ validation: %d rows  (%.1fs)", len(ds), time.time() - t0)

    # Train is very large (~307k rows, ~4GB). Download only if disk allows.
    log.info("Downloading NQ train (large – may take a while) ...")
    t0 = time.time()
    ds_train = load_dataset("google-research-datasets/natural_questions", split="train")
    log.info("NQ train: %d rows  (%.1fs)", len(ds_train), time.time() - t0)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dataset",
        choices=["msmarco", "nq", "triviaqa", "all"],
        default="all",
        help="Which dataset(s) to download",
    )
    p.add_argument(
        "--validation-only",
        action="store_true",
        default=False,
        help="Skip train splits (faster, enough for experiments)",
    )
    args = p.parse_args()

    targets = (
        ["msmarco", "nq", "triviaqa"] if args.dataset == "all" else [args.dataset]
    )

    for target in targets:
        if target == "msmarco":
            if args.validation_only:
                from datasets import load_dataset

                log.info("Downloading MS MARCO v2.1 validation only ...")
                t0 = time.time()
                ds = load_dataset("microsoft/ms_marco", "v2.1", split="validation")
                log.info("MS MARCO validation: %d rows  (%.1fs)", len(ds), time.time() - t0)
            else:
                download_msmarco()
        elif target == "triviaqa":
            download_triviaqa()
        elif target == "nq":
            if args.validation_only:
                from datasets import load_dataset

                log.info("Downloading NQ validation only ...")
                t0 = time.time()
                ds = load_dataset(
                    "google-research-datasets/natural_questions", split="validation"
                )
                log.info("NQ validation: %d rows  (%.1fs)", len(ds), time.time() - t0)
            else:
                download_nq()

    log.info("All requested datasets downloaded to HF cache.")


if __name__ == "__main__":
    main()
