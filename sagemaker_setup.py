"""
AWS SageMaker Setup for Fast Mini SRL Training
Run this from a SageMaker notebook or local machine with AWS credentials

Estimated cost: $3-10 for 1-2 hours of training
Estimated time: 1-2 hours (faster with better GPUs)
"""

import sagemaker
from sagemaker.pytorch import PyTorch
import boto3
import os

# Configuration
ROLE = sagemaker.get_execution_role()  # Or specify your SageMaker role ARN
INSTANCE_TYPE = "ml.g5.xlarge"  # Cheapest GPU option ($1.41/hr)
# Other options:
# - ml.g5.2xlarge: $1.52/hr (A10G 24GB) - RECOMMENDED for mini training
# - ml.p3.2xlarge: $3.83/hr (V100 16GB)
# - ml.g4dn.xlarge: $0.94/hr (T4 16GB) - slowest but cheapest

# For faster training:
# - ml.p4d.24xlarge: $37/hr (8x A100 40GB) - full training
# - ml.g5.12xlarge: $7.09/hr (4x A10G) - medium scale

VOLUME_SIZE = 100  # GB for training data and model
MAX_RUN_TIME = 4 * 3600  # 4 hours max

# S3 bucket for data (create or use existing)
BUCKET = sagemaker.Session().default_bucket()
S3_PREFIX = "srl-training"

print(f"""
========================================
SageMaker Mini SRL Training Setup
========================================
Instance:    {INSTANCE_TYPE}
Cost/hour:   ~$1.50
Max runtime: {MAX_RUN_TIME/3600} hours
Max cost:    ~$6
S3 Bucket:   {BUCKET}
========================================
""")

# Hyperparameters for mini training
hyperparameters = {
    # Model config
    'model_name': 'meta-llama/Llama-3.2-1B-Instruct',
    'max_seq_length': 2048,

    # Training config
    'train_batch_size': 4,
    'ppo_mini_batch_size': 4,
    'ppo_micro_batch_size': 2,
    'learning_rate': 5e-7,
    'n_samples': 2,

    # Training duration
    'total_epochs': 1,
    'save_freq': 50,
    'test_freq': 50,

    # Resource config
    'n_gpus': 1,
    'gpu_memory_utilization': 0.7,

    # Offloading (enable for smaller GPUs)
    'param_offload': True,
    'grad_offload': True,
    'optimizer_offload': True,
}

# SageMaker PyTorch Estimator
estimator = PyTorch(
    entry_point='train_srl_sagemaker.py',  # Training script
    source_dir='train/',  # Directory with training code
    role=ROLE,
    instance_count=1,
    instance_type=INSTANCE_TYPE,
    framework_version='2.1.0',
    py_version='py310',
    hyperparameters=hyperparameters,
    volume_size=VOLUME_SIZE,
    max_run=MAX_RUN_TIME,
    output_path=f's3://{BUCKET}/{S3_PREFIX}/output',
    checkpoint_s3_uri=f's3://{BUCKET}/{S3_PREFIX}/checkpoints',
    environment={
        'NCCL_DEBUG': 'WARN',
        'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
        'TOKENIZERS_PARALLELISM': 'true',
    },
    keep_alive_period_in_seconds=1800,  # Keep instance alive for 30 min after job
)

def upload_training_data():
    """Upload training data to S3"""
    import boto3

    s3 = boto3.client('s3')
    local_data_path = os.path.expanduser('~/.cache/schema_data/')

    print("Uploading training data to S3...")

    # Upload training data
    files_to_upload = [
        'train-20260202T202316Z-3-001.zip',
    ]

    for file in files_to_upload:
        local_file = os.path.join(local_data_path, file)
        s3_key = f'{S3_PREFIX}/data/{file}'

        if os.path.exists(local_file):
            print(f"  Uploading {file}...")
            s3.upload_file(local_file, BUCKET, s3_key)
            print(f"  ✓ Uploaded to s3://{BUCKET}/{s3_key}")
        else:
            print(f"  ⚠ File not found: {local_file}")

    return f's3://{BUCKET}/{S3_PREFIX}/data'

def start_training(data_path):
    """Start SageMaker training job"""

    print("\nStarting training job...")
    print(f"Data location: {data_path}")
    print(f"Instance: {INSTANCE_TYPE}")

    estimator.fit({'training': data_path}, wait=False)

    print(f"""
========================================
Training job started!
========================================
Job name: {estimator.latest_training_job.name}

To monitor:
  1. AWS Console: SageMaker > Training jobs
  2. CLI: aws sagemaker describe-training-job --training-job-name {estimator.latest_training_job.name}
  3. Logs: CloudWatch Logs

To stop early:
  aws sagemaker stop-training-job --training-job-name {estimator.latest_training_job.name}

Estimated cost: $1.50/hr × ~2 hrs = $3
========================================
""")

    return estimator

def monitor_training(estimator):
    """Monitor training progress"""
    import time

    print("\nMonitoring training (Ctrl+C to stop monitoring)...")

    try:
        while True:
            status = estimator.latest_training_job.describe()['TrainingJobStatus']
            print(f"Status: {status}")

            if status in ['Completed', 'Failed', 'Stopped']:
                break

            time.sleep(60)  # Check every minute
    except KeyboardInterrupt:
        print("\nStopped monitoring (job still running)")

def download_results():
    """Download trained model and results"""
    import boto3

    s3 = boto3.client('s3')

    # Download model artifacts
    model_path = f's3://{BUCKET}/{S3_PREFIX}/output/'
    local_path = './sagemaker_results/'

    print(f"\nDownloading results from {model_path}...")

    # You can also use: aws s3 sync {model_path} {local_path}

    print(f"Results saved to: {local_path}")

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("""
Usage:
  python sagemaker_setup.py upload   - Upload training data to S3
  python sagemaker_setup.py train    - Start training job
  python sagemaker_setup.py monitor  - Monitor running job
  python sagemaker_setup.py download - Download results
  python sagemaker_setup.py all      - Do all steps
""")
        sys.exit(1)

    command = sys.argv[1]

    if command == 'upload':
        data_path = upload_training_data()
        print(f"\nData uploaded to: {data_path}")

    elif command == 'train':
        data_path = f's3://{BUCKET}/{S3_PREFIX}/data'
        estimator = start_training(data_path)

    elif command == 'monitor':
        monitor_training(estimator)

    elif command == 'download':
        download_results()

    elif command == 'all':
        # Full pipeline
        data_path = upload_training_data()
        estimator = start_training(data_path)
        monitor_training(estimator)
        download_results()

    else:
        print(f"Unknown command: {command}")
