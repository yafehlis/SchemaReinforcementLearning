# Budget SRL Training Guide
## Testing Schema Reinforcement Learning Without Breaking the Bank

This guide shows you how to validate if SRL is promising before committing to expensive full-scale training.

---

## Quick Cost Comparison

| Option | Cost | Time | GPUs | Model Size | Expected Results |
|--------|------|------|------|------------|------------------|
| **Full Training** | $320-1,600 | 16-32 hrs | 8x A100 | 3B | Paper results (~80%) |
| **Mini SRL (Local)** | $0 | 2-4 hrs | 1-2x RTX 6000 | 1B | ~60-65% (proof of concept) |
| **Cloud Mini** | $10-30 | 2-4 hrs | 1x A100 40GB | 1B | ~60-65% |
| **Quick Test (100 steps)** | $2-5 | 30 min | 1x A100 | 1B | Validate pipeline works |

---

## Option 1: Mini-SRL on Your Hardware ⭐ RECOMMENDED

**Cost**: $0
**Hardware**: Your 2x RTX 6000 (48GB total)
**Time**: 2-4 hours

### Key Changes from Full Training:
- ✅ Use **LLaMA-3.2-1B** instead of 3B (3x less memory)
- ✅ Reduce batch sizes (4 vs 32)
- ✅ Shorter sequences (2048 vs 8192 tokens)
- ✅ Single GPU instead of 8
- ✅ Aggressive offloading enabled

### Quick Start:
```bash
# 1. Extract training data
cd ~/.cache/schema_data
unzip -j train-20260202T202316Z-3-001.zip "train/data/*" -d /home/yfehlis/projects/SchemaReinforcementLearning/train/data/

# 2. Run mini training
cd /home/yfehlis/projects/SchemaReinforcementLearning
chmod +x scripts/train_srl_mini.sh
CUDA_VISIBLE_DEVICES=0 bash scripts/train_srl_mini.sh
```

### What to Expect:
- Training will run on GPU 0 (GPU 1 is busy with vLLM)
- Should see accuracy improve from ~50% → 60-65% on schema tasks
- Gets checkpoints every 50 steps
- If you see improvement, SRL is working!

### How to Validate It's Working:
```bash
# During training, watch for:
# 1. "reward" increasing over time
# 2. "accuracy" improving
# 3. "validation_success_rate" going up

# Check tensorboard logs (if enabled):
tensorboard --logdir train/results/llama3.2-1b-srl-test

# Or just monitor console output for these metrics
```

---

## Option 2: Ultra-Quick Pipeline Test

**Goal**: Just verify the SRL pipeline works without full training
**Cost**: $0-2
**Time**: 30 minutes

Modify `train_srl_mini.sh` to add:
```bash
trainer.total_epochs=1
trainer.save_freq=10      # Save every 10 steps
trainer.test_freq=10      # Test every 10 steps
+trainer.max_steps=100    # Only run 100 steps total
```

This tests:
- ✅ Data loads correctly
- ✅ Reward model computes
- ✅ PPO updates run
- ✅ Checkpoints save

If this works, you know the full training will work.

---

## Option 3: Cloud Mini Training (1x GPU)

If local GPU is busy or you want slightly better results:

**Providers** (ranked by cost):
1. **Vast.ai**: ~$0.30-0.50/hr for A100 40GB
2. **RunPod**: ~$0.79/hr for A100 40GB
3. **Lambda Labs**: ~$1.10/hr for A100 40GB

**Setup**:
```bash
# On cloud instance:
git clone https://github.com/thunlp/SchemaReinforcementLearning.git
cd SchemaReinforcementLearning

# Download your training data
# (Upload from local or re-download)

# Run mini training
bash scripts/train_srl_mini.sh
```

**Cost**: 3 hours × $0.50/hr = **$1.50**

---

## Option 4: Sample a Tiny Dataset

Create a mini training set from just 1000 examples:

```bash
# Extract full data
cd ~/.cache/schema_data
unzip train-20260202T202316Z-3-001.zip

# Sample 1000 rows from training data
python3 << 'EOF'
import pandas as pd

# Load full dataset
df = pd.read_parquet('train/data/train_with_tool_ToS.parquet')
print(f"Full dataset: {len(df)} rows")

# Sample 1000 rows
df_mini = df.sample(n=1000, random_state=42)
df_mini.to_parquet('train/data/train_mini.parquet')

# Also sample validation set
df_val = pd.read_parquet('train/data/val_with_tool_ToS.parquet')
df_val_mini = df_val.sample(n=200, random_state=42)
df_val_mini.to_parquet('train/data/val_mini.parquet')

print(f"Created mini train: {len(df_mini)} rows")
print(f"Created mini val: {len(df_val_mini)} rows")
EOF

# Copy to project
cp train/data/*_mini.parquet /home/yfehlis/projects/SchemaReinforcementLearning/train/data/
```

Then modify `train_srl_mini.sh` to use:
```bash
data.train_files=["$DATA_PATH/train_mini.parquet"]
data.val_files=["$DATA_PATH/val_mini.parquet"]
```

**Benefit**: Even faster training (1-2 hours instead of 3-4)

---

## Option 5: Use Existing SFT Checkpoint

If the authors released their SFT checkpoint, you can:
1. Start from their SFT model
2. Run just a few hundred SRL steps
3. See if accuracy improves

Check HuggingFace for intermediate checkpoints:
- https://huggingface.co/HaolunLi

This is the cheapest way since SRL is the expensive part, and you skip SFT.

---

## What Results Tell You SRL is Promising?

### ✅ Good Signs:
1. **Reward increases**: Goes from negative to positive over time
2. **Accuracy improves**: Validation accuracy increases by 5-10%
3. **Schema compliance**: More outputs pass validation
4. **Learning curve**: Clear upward trend in metrics

### ⚠️ Bad Signs:
1. **Reward stays flat**: Model not learning from feedback
2. **Accuracy decreases**: Overfitting or bad hyperparameters
3. **High variance**: Reward/accuracy jumping around wildly
4. **No validation improvement**: Training accuracy up but validation flat

---

## Recommended Strategy

**Phase 1: Quick Validation (30 min, $0)**
```bash
# Run 100 steps on 1 GPU with 1B model
# Just verify pipeline works
trainer.max_steps=100
```

**Phase 2: Mini Training (3 hrs, $0)**
```bash
# If Phase 1 works, run mini training locally
# Use 1B model, 1 GPU, full mini dataset
bash scripts/train_srl_mini.sh
```

**Phase 3: Evaluate (30 min, $0)**
```bash
# Test mini checkpoint on schema benchmarks
# Compare: base 1B vs SFT 1B vs SRL 1B
# Expect: base ~40% → SFT ~50% → SRL ~60%
```

**Phase 4: Decision Point**
- If SRL shows 8-15% improvement over SFT: **promising!**
- Then decide if worth scaling to 3B model + 8 GPUs

---

## Example: Expected Results on 1B Model

| Checkpoint | Complex | Custom | Escape | Overall |
|-----------|---------|--------|--------|---------|
| Base LLaMA-1B | 35% | 25% | 15% | ~25% |
| After SFT | 50% | 40% | 30% | ~40% |
| After SRL | 60% | 50% | 40% | ~50% |

If you see this trend, SRL is working and worth scaling up.

---

## Troubleshooting

### "Out of Memory" errors:
```bash
# Reduce batch sizes further:
data.train_batch_size=2
actor_rollout_ref.actor.ppo_micro_batch_size=1
reward_model.micro_batch_size=1

# Or use gradient checkpointing:
actor_rollout_ref.actor.use_gradient_checkpointing=True
```

### "Data loading slow":
```bash
# Use fewer data samples per prompt:
data.n_samples=1  # Instead of 2 or 4
```

### Training seems stuck:
```bash
# Increase learning rate for faster convergence:
actor_rollout_ref.actor.optim.lr=1e-6  # Instead of 5e-7
```

---

## Cost Breakdown: Full vs Mini

### Full Training (Paper Results):
- GPUs: 8x A100 80GB
- Time: 20-30 hours
- Cost: $400-1,500
- Result: ~80% Complex, 72% overall

### Mini Training (Proof of Concept):
- GPUs: 1x RTX 6000 or A100 40GB
- Time: 2-4 hours
- Cost: $0-10
- Result: ~60% Complex (1B model)

### ROI Calculation:
```
Spend $10 on mini training
See 10-15% improvement
→ Confident full training worth $500

vs.

Spend $500 on full training
Maybe it doesn't work for your use case
→ Lost $500
```

---

## Next Steps After Mini Training

If mini SRL shows promise:

1. **Scale gradually**:
   - 1B → 3B model (2x cost)
   - 1 GPU → 2 GPUs → 4 GPUs → 8 GPUs
   - Each step validates before going bigger

2. **Optimize hyperparameters** on small scale first:
   - Learning rates
   - Reward coefficients
   - Sample counts

3. **Full training** only when confident it will work

---

## Files to Track

During mini training, check these:
```
train/results/llama3.2-1b-srl-test/
├── checkpoint-50/     # First checkpoint
├── checkpoint-100/    # Second checkpoint
├── logs/              # Training logs
└── metrics.json       # Accuracy/reward trends
```

Evaluate each checkpoint on SchemaBench to see progression.

---

**Bottom line**: Start with $0 mini training on your hardware. If you see 8-15% accuracy gains, SRL is promising for your use case. Then decide if full training is worth it.
