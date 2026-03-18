#!/bin/bash
set -e

apt-get update && apt-get install -y unzip curl

curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

cd /workspace

uv sync
uv run prepare-dataset
uv run train --epochs 100 --batch 32 --model-size n

cp -r models/burn_detector/weights /workspace/trained_weights
echo "Training complete! Weights saved to /workspace/trained_weights"
