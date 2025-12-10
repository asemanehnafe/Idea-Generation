import nbformat
from nbformat.v4 import new_code_cell

NB = "train.ipynb"

config_code = """\
from datetime import datetime

# ================== CONFIG ==================
MODEL_NAME = '/home/moein_salimi/PLLMS/unsloth-Qwen2.5-3B-Instruct-unsloth-bnb-4bit'
USE_VLLM = False
MAX_SEQ_LENGTH = 4096
MAX_PROMPT_LENGTH = 2048
MAX_COMPLETION_LENGTH = MAX_SEQ_LENGTH - MAX_PROMPT_LENGTH
LORA_RANK = 64
LORA_ALPHA = 64
LOAD_IN_4BIT = True
GPU_MEMORY_UTILIZATION = 1.0

RUN_DESC = ""
CUDA_VISIBLE_DEVICES = "3"

# Random State Configuration
RANDOM_STATE = 3407
TORCH_SEED = 42
NUMPY_SEED = 42

# Training Configuration
LEARNING_RATE = 1e-5
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.99
WEIGHT_DECAY = 0.1
WARMUP_STEPS = 7
LR_SCHEDULER_TYPE = "cosine"
OPTIM = "adamw_torch"
EPSILON = 0.2
BETA = 0.0

# Validation Configuration
EVAL_STEPS = 16
LOG_VALIDATION = True

# Training Loop Settings
PER_DEVICE_TRAIN_BATCH_SIZE = 8
PER_DEVICE_EVAL_BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 1
NUM_GENERATIONS = 4
SAVE_STEPS = 64
MAX_GRAD_NORM = 0.1
TEMPERATURE = 1.0
NUM_TRAIN_EPOCHS = 30

# Data Configuration
NUM_DOCUMENTS = 128
TRAIN_SPLIT = 0.7
DATA_PATH = "./data/dataset.pkl"
EXAMPLES_PATH = "./data/idea_kshots.xlsx"
ERROR_LOG_PATH = "error_log.log"
TRAINING_LOG_PATH = "training_log.json"
VALIDATION_LOG_PATH = "validation_log.json"
VALIDATION_METRICS_PATH = "val_metrics.json"
CONFIGS_PATH = "configs.json"

# Reward Function Configuration
REWARD_API_URL = "https://gw.ai-platform.ir/v1"
REWARD_API_KEY = "hTQSRchoqsaXBEtFp4tG994VgvCVEaoBDuYTPUZTbYdhMFQ4Rc31xYWoHkRfxTAB"
REWARD_MODEL_LIST = ["Qwen2.5-72B-Instruct", "Qwen3-32B", "Llama-4-Scout-17B-16E-Instruct"]
REWARD_MODEL_INDEX = 0
REWARD_PRMPT_INDEX = 104

# Prompt Configuration
IDEA_PRMPT_INDEX = 4
SYSTEM_PROMPT_TEMPLATE = \"\"\"...your prompt...\"\"\".strip()

USER_PROMPT_SUFFIX = \"\"\"...your suffix...\"\"\".strip()

# Environment Configuration
WANDB_DISABLED = "true"

# Output Configuration
def get_run_name():
    model_name = MODEL_NAME.split("/")[-1].replace("-", "_").replace("Instruct","I")
    now = datetime.now()
    name = f"ptr{IDEA_PRMPT_INDEX}.{REWARD_PRMPT_INDEX}_d{NUM_DOCUMENTS}_e{NUM_TRAIN_EPOCHS}_{model_name}_lr{LEARNING_RATE}_t{TEMPERATURE}_ε{EPSILON}_β{BETA}_g{NUM_GENERATIONS}_r{LORA_RANK}_α{LORA_ALPHA}_btv{PER_DEVICE_TRAIN_BATCH_SIZE}.{PER_DEVICE_EVAL_BATCH_SIZE}_dt{now.strftime('%m.%d.%H:%M')}"
    if RUN_DESC:
        name += f"_{RUN_DESC}"
    return name

def get_results_dir(run_name=None):
    if run_name is None:
        run_name = get_run_name()
    return f"results/{run_name}"
# ============================================
"""

nb = nbformat.read(NB, as_version=4)

# Insert only if not already present
if not any(c.cell_type=="code" and "MODEL_NAME" in c.source for c in nb.cells[:1]):
    nb.cells.insert(0, new_code_cell(config_code))
    nbformat.write(nb, NB)
    print("[OK] Config cell inserted at top of train.ipynb")
else:
    print("[SKIP] Config already present")
