from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

def load_llm_model(model_name: str, device: str = "cuda"): 
    """
    Loads a pre-trained Large Language Model and its tokenizer.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    return tokenizer, model

def get_model_size(model: torch.nn.Module): 
    """
    Calculates the total number of parameters in a model.
    """
    total_params = sum(p.numel() for p in model.parameters())
    return total_params
