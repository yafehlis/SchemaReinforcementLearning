# Schema Reinforcement Learning - Evaluation Guide

## Quick Start

Once you have downloaded the evaluation data to `schemabench/data/`, run:

```bash
# Step 1: Test run (5-10 min)
./run_test_eval.sh

# Step 2: Full evaluation (20-30 min)
./run_full_schema_eval.sh

# Step 3: Analyze results
./analyze_results.sh
```

## Detailed Commands

### 1. Test Evaluation (Complex benchmark only)
Validates setup before full run:
```bash
./run_test_eval.sh
```
- Runs: ~100 test cases
- Expected: 70-85% accuracy
- Output: `schemabench/results/test_complex.jsonl`

### 2. Full Schema Evaluation
Main evaluation reproducing paper results:
```bash
./run_full_schema_eval.sh
```
- Runs: Complex, Custom, Escape benchmarks
- Total: 300 test cases
- Expected: ~72.5% overall accuracy
- Output: `schemabench/results/llama3_2_3b_srl_schema.jsonl`

### 3. Results Analysis
Compares results with paper baseline:
```bash
./analyze_results.sh schemabench/results/llama3_2_3b_srl_schema.jsonl
```

Outputs:
- Overall accuracy
- Per-benchmark breakdown
- Comparison with paper results
- Error statistics

## Expected Results (from paper)

| Benchmark | Target Accuracy |
|-----------|----------------|
| Complex   | 82.25%         |
| Custom    | 66.13%         |
| Escape    | 69.10%         |
| **Overall** | **72.50%**   |

Results within ±5% are considered successful reproduction.

## Monitoring Progress

### Watch GPU usage:
```bash
watch -n 1 nvidia-smi
```

### Monitor results file:
```bash
tail -f schemabench/results/llama3_2_3b_srl_schema.jsonl
```

### Check VLLM server logs:
```bash
tail -f /tmp/claude-1008/-home-yfehlis-projects-SchemaReinforcementLearning/tasks/bca0471.output
```

## Manual Evaluation Commands

### Test specific benchmark:
```bash
source venv/bin/activate
export CODELINKER_CONFIG="$PWD/private.toml"
export CONCURRENCY=16

# Complex only
python schemabench/unionbench.py \
    --model llama3_2_3b_srl \
    --save_path ./schemabench/results/complex.jsonl \
    --subset True \
    --test_category complex \
    --n 3 \
    --temperature 0.0 \
    --seed 42

# Custom only
python schemabench/unionbench.py \
    --model llama3_2_3b_srl \
    --save_path ./schemabench/results/custom.jsonl \
    --subset True \
    --test_category custom \
    --n 3 \
    --temperature 0.0 \
    --seed 42

# Escape only
python schemabench/unionbench.py \
    --model llama3_2_3b_srl \
    --save_path ./schemabench/results/escape.jsonl \
    --subset True \
    --test_category escape \
    --n 3 \
    --temperature 0.0 \
    --seed 42
```

## Troubleshooting

### If evaluation fails:
1. Check data files exist: `ls schemabench/data/*/test/*.json`
2. Verify VLLM is running: `curl http://127.0.0.1:8001/v1/models`
3. Test CodeLinker: `source venv/bin/activate && python -c "from codelinker import CodeLinker, CodeLinkerConfig; import asyncio; asyncio.run(CodeLinker(CodeLinkerConfig.from_toml('private.toml')).exec([{'role':'user','content':'test'}], 'llama3_2_3b_srl'))"`

### If results are lower than expected:
- Verify correct model: `HaolunLi/LLaMA-3.2-3B-SRL` (not base LLaMA)
- Check seed: `--seed 42` and `export BENCHMARK_SUBSET_SEED=42`
- Ensure `--subset True` is set

### If running out of memory:
Lower concurrency:
```bash
export CONCURRENCY=8  # or even 4
```

## Configuration

Current settings (in scripts):
- **Model**: llama3_2_3b_srl (on localhost:8001)
- **Concurrency**: 16 parallel requests
- **Temperature**: 0.0 (deterministic)
- **Seed**: 42
- **N-shot**: 3 (for schema benchmarks), 0 (for test)
- **Subset**: True (faster evaluation)

## System Status

VLLM server is running in background (task ID: bca0471)
- Port: 8001
- GPU: 1 (88.7GB / 97.9GB used)
- Model: HaolunLi/LLaMA-3.2-3B-SRL
- Status: Ready for evaluation
