#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export PYTHONPATH="$root/src:$root${PYTHONPATH:+:$PYTHONPATH}"
"${PYTHON:-python3}" scripts/figures/overview.py
chrome="${CHROME_BIN:-}"
if [ -z "$chrome" ]; then
  for c in "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" google-chrome chromium chromium-browser; do
    if command -v "$c" >/dev/null 2>&1 || [ -x "$c" ]; then chrome="$c"; break; fi
  done
fi
"$chrome" --headless --disable-gpu --no-pdf-header-footer --print-to-pdf="$root/figures/fig1_overview2026.pdf" \
  "file://$root/figures/fig1_overview2026.html" >/dev/null 2>&1
rm -f figures/fig1_overview2026.html
