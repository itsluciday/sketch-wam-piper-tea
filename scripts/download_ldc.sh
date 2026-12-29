#!/usr/bin/env bash
# Fetch the LDC edge detector (https://github.com/xavysp/LDC) at a pinned commit and check both files.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
base=https://raw.githubusercontent.com/xavysp/LDC/8b6e3280c03b6a7cd81beb4bc2ba4edde99b789c
mkdir -p third_party/ldc
curl -fsSL -o third_party/ldc/modelB4.py "$base/modelB4.py"
curl -fsSL -o third_party/ldc/16_model.pth "$base/checkpoints/BIPED/16/16_model.pth"
sha256sum -c - <<'SUMS'
c101ef3cd94b534a0c508804019de9de952f06affc065ac9c59a059a716d4dd8  third_party/ldc/modelB4.py
d236d6bf243159c6e1ae9d18d28e06bb7d2575ccb14a30180b84a3ff8452244b  third_party/ldc/16_model.pth
SUMS
