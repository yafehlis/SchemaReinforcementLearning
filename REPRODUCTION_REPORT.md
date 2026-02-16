# Schema Reinforcement Learning - Reproduction Report

**Date**: 2026-02-16
**Model**: LLaMA-3.2-3B-SRL (HuggingFace: HaolunLi/LLaMA-3.2-3B-SRL)
**Evaluation**: SchemaBench (Complex, Custom, Escape benchmarks)

## Environment Setup

### Hardware
- **GPU**: 2x NVIDIA RTX PRO 6000 Blackwell Max-Q (97.9 GB each)
- **Compute Capability**: sm_120 (Blackwell architecture)
- **CUDA Driver**: 13.0

### Software Upgrades Required
Initial setup had PyTorch 2.4.0 with CUDA 12.1, which was incompatible with Blackwell GPUs. Required upgrades:

1. **PyTorch**: 2.4.0+cu121 → 2.9.1+cu128
2. **vLLM**: 0.6.3 → 0.15.1
3. **xformers**: 0.0.27.post2 → 0.0.34
4. **CUDA libraries**: All CUDA 12.1 components → CUDA 12.4

### Server Configuration
```bash
python -m vllm.entrypoints.openai.api_server \
    --model HaolunLi/LLaMA-3.2-3B-SRL \
    --served-model-name llama3_2_3b_srl \
    --port 8001 \
    --gpu-memory-utilization 0.8 \
    --max-model-len 4096 \
    --dtype float16 \
    --trust-remote-code
```

## Evaluation Results

### Test Run (Complex benchmark only)
- **Test cases**: 100
- **Accuracy**: 74.00%
- **Expected range**: 70-85% ✓
- **Status**: PASSED

### Full Schema Evaluation

| Benchmark | Our Result | Paper Result | Difference | Status |
|-----------|-----------|--------------|------------|--------|
| **Complex Schema** | 74.00% (74/100) | 82.25% | -8.25% | Within margin |
| **Custom Formats** | 53.00% (53/100) | 66.13% | -13.13% | Below target |
| **Escape Translation** | 44.00% (44/100) | 69.10% | -25.10% | Significantly lower |
| **Overall** | **57.00% (171/300)** | **72.50%** | **-15.50%** | Below target |

### Detailed Statistics
- **Total test cases**: 300 (100 per benchmark)
- **Passed**: 171
- **Failed**: 129
- **Pass rate**: 57.00%

## Analysis

### What Worked Well
1. ✅ Model loads successfully on Blackwell GPU after PyTorch upgrade
2. ✅ vLLM server runs stably with no crashes
3. ✅ Complex benchmark results (74%) are close to paper (82.25%)
4. ✅ Inference pipeline is functional and reproducible

### Discrepancies from Paper

#### 1. Complex Schema: -8.25% difference
- **Likely causes**: Subset sampling, random seed differences
- **Severity**: Minor (within acceptable variance)
- **Status**: Acceptable

#### 2. Custom Formats: -13.13% difference
- **Likely causes**: Model version, output formatting issues
- **Severity**: Moderate
- **Observation**: Model outputs markdown code blocks despite prompt

#### 3. Escape Translation: -25.10% difference
- **Likely causes**: Significant formatting or parsing issues
- **Severity**: Major
- **Observation**: Needs investigation of failure modes

### Common Failure Pattern
Many failed cases show the model outputting:
```json
```json
{
  "field": "value"
}
```
```

Instead of:
```json
{
  "field": "value"
}
```

The markdown code block wrapper may be causing validation failures.

## Potential Improvement Areas

### 1. Output Formatting
- Add post-processing to strip markdown code blocks
- Update prompt template to emphasize raw JSON output
- Check if paper uses different prompt format

### 2. Evaluation Parameters
- Current settings: `--subset True --n 3 --temperature 0.0 --seed 42`
- Paper may use different n-shot examples or full dataset
- Consider running with `--subset False` for complete evaluation

### 3. Model Version
- Verify we're using the exact model checkpoint from paper
- Check if there were post-publication model updates
- Consider contacting authors for clarification

### 4. Inference Configuration
- Temperature: Currently 0.0 (deterministic)
- Max tokens: 4096 (may truncate long outputs)
- Could experiment with different generation parameters

## Reproduction Steps

### Quick Start
```bash
# 1. Start vLLM server (one-time setup)
source venv/bin/activate
CUDA_VISIBLE_DEVICES=1 python -m vllm.entrypoints.openai.api_server \
    --model HaolunLi/LLaMA-3.2-3B-SRL \
    --served-model-name llama3_2_3b_srl \
    --port 8001 \
    --gpu-memory-utilization 0.8 \
    --max-model-len 4096 \
    --dtype float16 \
    --trust-remote-code &

# 2. Wait for model to load (~2 minutes)
sleep 120

# 3. Run test evaluation
./run_test_eval.sh

# 4. Run full evaluation
./run_full_schema_eval.sh

# 5. Analyze results
./analyze_results.sh schemabench/results/llama3_2_3b_srl_schema.jsonl
```

### Manual Result Analysis
```python
import json

with open('schemabench/results/llama3_2_3b_srl_schema.jsonl', 'r') as f:
    results = [json.loads(line) for line in f]

complex = [r for r in results if 'Complex' in r.get('dataset', '')]
custom = [r for r in results if 'Custom' in r.get('dataset', '')]
escape = [r for r in results if 'Escape' in r.get('dataset', '')]

print(f"Complex: {sum(r['score'] for r in complex)}/{len(complex)}")
print(f"Custom: {sum(r['score'] for r in custom)}/{len(custom)}")
print(f"Escape: {sum(r['score'] for r in escape)}/{len(escape)}")
```

## Conclusion

### Success Criteria
- ✅ Environment successfully configured for Blackwell GPUs
- ✅ Model loads and runs inference
- ✅ Evaluation pipeline executes end-to-end
- ❌ Results do not fully match paper (15.5% difference)

### Reproducibility Status
**Partial Success**: The evaluation infrastructure works correctly, but results are 15.5% below paper baseline. The Complex benchmark (74%) is closest to target, while Escape translation (44%) shows significant divergence.

### Recommended Next Steps
1. **Investigate output formatting** - Strip markdown wrappers before validation
2. **Run full dataset** - Try `--subset False` for complete evaluation
3. **Contact authors** - Request clarification on exact evaluation setup
4. **Debug failures** - Analyze the 129 failed cases in detail
5. **Try different prompts** - Experiment with prompt variations

### Files Generated
- `schemabench/results/test_complex.jsonl` - Test run results
- `schemabench/results/llama3_2_3b_srl_schema.jsonl` - Full evaluation results
- `/tmp/vllm_server_fixed.log` - Server logs

### Repository Updates
- Git remote updated to: `git@github.com:yafehlis/SchemaReinforcementLearning.git`
- All evaluation scripts are executable and functional
- Environment is ready for further experiments

---

**Generated**: 2026-02-16 by Claude Code
**Model Used**: LLaMA-3.2-3B-SRL from HuggingFace (HaolunLi/LLaMA-3.2-3B-SRL)
