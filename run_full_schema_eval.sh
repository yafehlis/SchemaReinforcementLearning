#!/bin/bash
# Full schema evaluation: Complex, Custom, Escape benchmarks
# This is the main evaluation to reproduce paper results

set -e

source venv/bin/activate

export CODELINKER_CONFIG="$PWD/private.toml"
export CONCURRENCY=16
export BENCHMARK_SUBSET_SEED=42

echo "=========================================="
echo "Running FULL SCHEMA evaluation"
echo "Model: llama3_2_3b_srl"
echo "Benchmarks: Complex, Custom, Escape"
echo "Expected: 300 total test cases"
echo "Target accuracy: 72.5% (paper baseline)"
echo "Estimated time: 20-30 minutes"
echo "=========================================="
echo ""

python schemabench/unionbench.py \
    --model llama3_2_3b_srl \
    --save_path ./schemabench/results/llama3_2_3b_srl_schema.jsonl \
    --subset True \
    --test_category schema \
    --n 3 \
    --temperature 0.0 \
    --seed 42

echo ""
echo "=========================================="
echo "Full schema evaluation complete!"
echo "Results saved to: schemabench/results/llama3_2_3b_srl_schema.jsonl"
echo "=========================================="
echo ""
