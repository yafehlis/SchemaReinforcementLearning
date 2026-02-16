#!/bin/bash
# Quick SRL Test - Validates setup and runs mini training
# Cost: $0, Time: 2-4 hours

set -e

echo "=========================================="
echo "Budget SRL Training - Quick Start"
echo "=========================================="
echo ""

# Step 1: Check if training data exists
echo "Step 1: Checking training data..."
if [ ! -f "train/data/train_with_tool_ToS.parquet" ]; then
    echo "Training data not found. Extracting..."

    if [ -f "$HOME/.cache/schema_data/train-20260202T202316Z-3-001.zip" ]; then
        cd $HOME/.cache/schema_data
        unzip -j train-20260202T202316Z-3-001.zip "train/data/*" -d /home/yfehlis/projects/SchemaReinforcementLearning/train/data/
        cd /home/yfehlis/projects/SchemaReinforcementLearning
        echo "✓ Training data extracted"
    else
        echo "ERROR: Training data not downloaded!"
        echo "Please download from Google Drive or Tsinghua Cloud first."
        exit 1
    fi
else
    echo "✓ Training data found"
fi

# Step 2: Check GPU availability
echo ""
echo "Step 2: Checking GPU availability..."
nvidia-smi --query-gpu=index,name,memory.free --format=csv,noheader,nounits | while read line; do
    echo "  GPU: $line"
done

# Recommend using GPU 0 (GPU 1 is running vLLM)
echo "Note: Using GPU 0 (GPU 1 is running vLLM server)"

# Step 3: Check dependencies
echo ""
echo "Step 3: Checking dependencies..."
source venv/bin/activate

python -c "import torch; import transformers; import datasets; print('✓ Core dependencies OK')" || {
    echo "ERROR: Missing dependencies. Run pip install -r requirements.txt"
    exit 1
}

# Step 4: Create results directory
echo ""
echo "Step 4: Creating results directory..."
mkdir -p train/results
echo "✓ Results directory ready"

# Step 5: Show configuration
echo ""
echo "=========================================="
echo "Training Configuration:"
echo "=========================================="
echo "Model:          LLaMA-3.2-1B-Instruct (instead of 3B)"
echo "GPUs:           1 (GPU 0)"
echo "Batch size:     4 (instead of 32)"
echo "Sequence len:   2048 (instead of 8192)"
echo "Expected time:  2-4 hours"
echo "Cost:           $0 (local)"
echo ""
echo "What to expect:"
echo "- Initial accuracy: ~30-40%"
echo "- Target accuracy:  ~55-65%"
echo "- This proves SRL works before spending $$$"
echo ""
echo "=========================================="

# Step 6: Ask for confirmation
read -p "Start mini SRL training? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Training cancelled."
    exit 0
fi

# Step 7: Run training
echo ""
echo "Starting mini SRL training..."
echo "Logs will be saved to: train/results/llama3.2-1b-srl-test/"
echo ""
echo "Monitor with: tail -f train/results/llama3.2-1b-srl-test/train.log"
echo ""

CUDA_VISIBLE_DEVICES=0 bash scripts/train_srl_mini.sh 2>&1 | tee train/results/mini_srl_training.log

echo ""
echo "=========================================="
echo "Training complete!"
echo "Check results in: train/results/llama3.2-1b-srl-test/"
echo ""
echo "Next steps:"
echo "1. Evaluate checkpoint on SchemaBench"
echo "2. Compare with base 1B model"
echo "3. If improved 10%+, scale to 3B model"
echo "=========================================="
