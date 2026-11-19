#!/usr/bin/env bash
set -euo pipefail

# Download the mixed Cantonese/English speech corpus into Dataset-Cantonese-Training/.
# Requires git-lfs. git-xet: https://hf.co/docs/hub/git-xet

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/Dataset-Cantonese-Training"

curl -sSfL https://hf.co/git-xet/install.sh | sh

mkdir -p "$DEST"
cd "$DEST"

# JackyHoCL/cleaned_mixed_cantonese_and_english_speech
git clone https://huggingface.co/datasets/JackyHoCL/cleaned_mixed_cantonese_and_english_speech
