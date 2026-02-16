#!/bin/bash
# Quick test evaluation on Complex benchmark only
# This validates the setup before running the full evaluation

set -e

source venv/bin/activate

export CODELINKER_CONFIG="$PWD/private.toml"
export CONCURRENCY=16
export BENCHMARK_SUBSET_SEED=42

echo "=========================================="
echo "Running TEST evaluation (Complex only)"
echo "Model: llama3_2_3b_srl"
echo "Expected: ~100 test cases, 70-85% accuracy"
echo "Estimated time: 5-10 minutes"
echo "=========================================="
echo ""

python schemabench/unionbench.py \
    --model llama3_2_3b_srl \
    --save_path ./schemabench/results/test_complex.jsonl \
    --subset True \
    --test_category complex \
    --n 0 \
    --temperature 0.0 \
    --seed 42

echo ""
echo "=========================================="
echo "Test evaluation complete!"
echo "Results saved to: schemabench/results/test_complex.jsonl"
echo "=========================================="
echo ""
echo "Calculating accuracy..."
cat schemabench/results/test_complex.jsonl | jq -s 'map(.score) | add / length * 100' | xargs printf "Accuracy: %.2f%%\n"
echo ""
