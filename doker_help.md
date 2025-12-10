
# 🚀 Training with Unsloth, Docker, and GPU

This repository provides a complete setup to run GPU-accelerated AI model training using **Unsloth** inside a **Docker** container. This ensures a reproducible, isolated, and easy-to-manage environment.

This setup is configured for NVIDIA GPUs and is based on the official Unsloth recommendations, using a container with the **CUDA 12.1 Toolkit**.

**Important Note on CUDA Versions:** Your **host machine** needs an NVIDIA driver compatible with CUDA 13 (e.g., version 525.60.13 or newer). The Docker container itself will run the specific **CUDA 12.1 Toolkit**, which is the version Unsloth is optimized for. The host driver provides the kernel-level interface, and the container provides the userspace libraries. They do not need to be the exact same version.

-----

## \#\# Prerequisites

Before you begin, ensure you have the following installed on your host machine (your main Linux OS):

1.  **NVIDIA GPU:** A modern NVIDIA GPU (e.g., Ampere or newer architecture is recommended).
2.  **NVIDIA Driver:** A recent driver for your GPU. You can check your driver version by running:
    ```bash
    nvidia-smi
    ```
    Ensure the "CUDA Version" displayed in the top right is 12.1 or higher.
3.  **Docker Engine:** [Install Docker Engine](https://docs.docker.com/engine/install/) for your Linux distribution.
4.  **NVIDIA Container Toolkit:** This is the crucial component that allows Docker containers to access your host's GPU.
      * [Follow the official installation guide here](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

-----

## \#\# Project Structure

Create a directory for your project and place the following four files inside it:

```
unsloth-docker-project/
├── Dockerfile
├── requirements.txt
├── train.py
└── README.md         (This file)
```

-----

## \#\# File Contents

Here are the contents for each file.

### \#\#\# 1. `Dockerfile`

This file defines the blueprint for our Docker image. It starts from an official NVIDIA CUDA base image, installs Python and Unsloth, and sets up the environment.

```dockerfile
# Use the official NVIDIA CUDA 12.1.1 development image on Ubuntu 22.04
# This image contains the CUDA toolkit and cuDNN, which are necessary for GPU acceleration.
# The "devel" version includes compilers and headers needed to build packages like bitsandbytes.
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

# Set the working directory inside the container
WORKDIR /app

# Set environment variables to prevent interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system dependencies: Python, pip, and git
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy the Python requirements file into the container
COPY requirements.txt .

# Install Python packages using pip
# We use --no-cache-dir to keep the image size smaller.
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code (e.g., your training script)
COPY . .

# Define the default command to run when the container starts
CMD ["python3", "train.py"]
```

### \#\#\# 2. `requirements.txt`

This file lists the Python libraries we need. We specify `unsloth[cu121]` to get the version compiled for CUDA 12.1, matching our base Docker image.

```txt
# Unsloth with CUDA 12.1 support
unsloth[cu121]

# Core ML/PyTorch libraries
torch
transformers
datasets
accelerate
bitsandbytes

# LoRA and training utilities
peft
trl
```

### \#\#\# 3. `train.py`

This is a sample training script that fine-tunes a small model (`unsloth/mistral-7b-v0.1-bnb-4bit`) on a sample dataset. It's designed to be a quick test to confirm that Unsloth is using the GPU correctly.

```python
import torch
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import FastLanguageModel

# Check if a GPU is available and CUDA is enabled
if not torch.cuda.is_available():
    raise SystemExit("GPU not available. This script requires a GPU with CUDA.")

print("✅ GPU and CUDA are available.")
print(f"CUDA device count: {torch.cuda.device_count()}")
print(f"Current CUDA device: {torch.cuda.current_device()}")
print(f"Device name: {torch.cuda.get_device_name(torch.cuda.current_device())}")

# 1. Load a model using Unsloth's FastLanguageModel for 2x faster training
max_seq_length = 2048
dtype = None # Let unsloth decide, or set torch.bfloat16 if supported
load_in_4bit = True

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/mistral-7b-v0.1-bnb-4bit", # A small, fast model for testing
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)
print("✅ Model and tokenizer loaded.")

# 2. Add LoRA adapters for parameter-efficient fine-tuning
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = True,
    random_state = 42,
    max_seq_length = max_seq_length,
)
print("✅ LoRA adapters added.")


# 3. Load a dataset
# The alpaca dataset is a classic for instruction-following fine-tunes.
# We use a tiny slice for a quick demonstration.
alpaca_prompt = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{}

### Response:
{}"""

def formatting_prompts_func(examples):
    instructions = examples["instruction"]
    outputs = examples["output"]
    texts = []
    for instruction, output in zip(instructions, outputs):
        text = alpaca_prompt.format(instruction, output)
        texts.append(text)
    return { "text" : texts, }

dataset = load_dataset("yahma/alpaca-cleaned", split = "train[:2%]") # Use a small part for a quick test
dataset = dataset.map(formatting_prompts_func, batched = True,)
print("✅ Dataset loaded and formatted.")

# 4. Configure and run the trainer
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    dataset_num_proc = 2,
    packing = False,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        max_steps = 20, # Run for only 20 steps for a quick test
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 42,
        output_dir = "outputs",
    ),
)

print("🚀 Starting training...")
trainer_stats = trainer.train()
print("🎉 Training complete!")
print(trainer_stats)

```

-----

## \#\# How to Make It Up and Run It

Follow these steps in your terminal from inside the `unsloth-docker-project` directory.

### \#\#\# Step 1: Build the Docker Image

This command reads the `Dockerfile`, downloads the base image, installs all dependencies, and creates a local Docker image named `unsloth-trainer`. This may take 5-15 minutes, depending on your internet connection.

```bash
docker build -t unsloth-trainer .
```

### \#\#\# Step 2: Run the Training Container

This is the final step. The command below starts a new container from the `unsloth-trainer` image and begins the training process defined in `train.py`.

**Key Command Flags:**

  * `--gpus all`: **This is the most important part.** It grants the container access to all available NVIDIA GPUs on your machine.
  * `--rm`: Automatically removes the container once it finishes running, keeping your system clean.
  * `-it`: Runs the container in interactive mode so you can see the training logs and progress in your terminal.

<!-- end list -->

```bash
docker run --gpus all --rm -it unsloth-trainer
```

You should see output confirming GPU detection, model download, and then the training progress from the `trl` trainer. If it runs without CUDA errors, your setup is correct\!

### \#\#\# (Optional) Mounting Volumes for Data

To save your trained models or load large datasets without rebuilding the image, you should mount a local directory into the container.

For example, if you have a `data` directory in your project for models and datasets:

```bash
# Create a data directory on your host
mkdir -p data/datasets
mkdir -p results/final-model

# Run the container, mounting the local 'results' dir to '/app/outputs' inside the container
docker run --gpus all --rm -it \
  -v $(pwd)/results:/app/outputs \
  unsloth-trainer
```

Now, the final model saved in the `/app/outputs` directory inside the container will persist in the `results` directory on your host machine after the container exits.