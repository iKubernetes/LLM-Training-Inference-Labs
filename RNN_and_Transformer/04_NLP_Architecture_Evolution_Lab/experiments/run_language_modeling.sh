#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
python scripts/train.py --suite language_modeling "$@"
