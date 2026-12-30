#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash build.sh -p:SharpBindLocalWheel=true
python -m pip install --no-index --find-links dist/local --force-reinstall --no-deps raconn
python tests/python/smoke.py
