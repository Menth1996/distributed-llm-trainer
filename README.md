# Distributed LLM Trainer

## A Python Framework for Efficient Distributed Training and Fine-tuning of Large Language Models

![Distributed Training](https://miro.medium.com/v2/resize:fit:1400/1*tX_201_6-6-Q-X-P-Q-X-Q.png)

This repository provides a robust and scalable Python framework for distributed training and fine-tuning of Large Language Models (LLMs). Leveraging state-of-the-art techniques like FSDP (Fully Sharded Data Parallel) and DeepSpeed, this project aims to democratize access to efficient LLM training on commodity hardware and cloud environments. It supports various LLM architectures and offers flexible configurations for different training scenarios.

## Features

- **Distributed Training**: Seamless integration with PyTorch Distributed (DDP, FSDP) and DeepSpeed for multi-GPU and multi-node training.
- **LLM Fine-tuning**: Support for fine-tuning popular LLMs (e.g., Llama, Mistral, GPT-2) on custom datasets.
- **Configuration Management**: Flexible YAML-based configuration for hyper-parameters, model architectures, and training strategies.
- **Data Handling**: Efficient data loading and preprocessing pipelines for large text datasets.
- **Experiment Tracking**: Integration with MLflow or Weights & Biases for logging metrics, parameters, and model checkpoints.
- **Performance Optimization**: Techniques like mixed-precision training, gradient accumulation, and checkpointing.

## Installation

To get started with the Distributed LLM Trainer, clone the repository and install the required dependencies:

```bash
git clone https://github.com/Menth1996/distributed-llm-trainer.git
cd distributed-llm-trainer
pip install -r requirements.txt
```

## Usage

### Example: Fine-tuning Llama-2 with FSDP

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from accelerate import Accelerator
from datasets import load_dataset

# 1. Configuration (simplified for example)
config = {
    "model_name": "meta-llama/Llama-2-7b-hf",
    "dataset_name": "tatsu-lab/alpaca",
    "output_dir": "./output",
    "num_epochs": 3,
    "batch_size": 4,
    "learning_rate": 2e-5,
}

# 2. Initialize Accelerator for distributed training
accelerator = Accelerator()

# 3. Load Model and Tokenizer
tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
model = AutoModelForCausalLM.from_pretrained(config["model_name"])

# 4. Load and Preprocess Data (simplified)
dataset = load_dataset(config["dataset_name"], split="train")
def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=512)
tokenized_dataset = dataset.map(tokenize_function, batched=True)

# 5. Prepare for Distributed Training
model, train_dataloader, _ = accelerator.prepare(
    model, torch.utils.data.DataLoader(tokenized_dataset, batch_size=config["batch_size"])
)

# 6. Training Loop (simplified)
for epoch in range(config["num_epochs"]):
    model.train()
    for batch in train_dataloader:
        # Forward pass, loss calculation, backward pass, optimizer step
        pass # Placeholder for actual training logic
    accelerator.print(f"Epoch {epoch+1} complete.")

accelerator.wait_for_everyone()
accelerator.save_state(config["output_dir"])
print("Distributed LLM training complete!")
```

## Project Structure

```
distributed-llm-trainer/
├── src/
│   ├── __init__.py
│   ├── model.py            # LLM model definition and loading utilities
│   ├── trainer.py          # Distributed training loop and optimization strategies
│   ├── data_loader.py      # Data loading, preprocessing, and tokenization
│   ├── utils.py            # General utility functions
├── configs/
│   ├── default_config.yaml # Default training configurations
│   └── fsdp_config.yaml    # FSDP-specific configurations
├── data/
│   └── .gitkeep            # Placeholder for datasets
├── examples/
│   └── train_llama.py      # Example script for training a Llama model
├── tests/
│   └── test_trainer.py     # Unit tests for training components
├── requirements.txt        # Python dependencies
├── Dockerfile              # Dockerfile for containerization
├── README.md               # Project overview and documentation
└── LICENSE                 # License file
```

## Contributing

We welcome contributions! Please see `CONTRIBUTING.md` for guidelines on how to submit pull requests, report bugs, and suggest new features.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
