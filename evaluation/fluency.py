"""Optional reference-free fluency scorer, with token-weighted NLL."""
import math

def perplexity(text: str, model_name: str = "facebook/xglm-564M", stride: int = 256):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if not text.strip():
        raise ValueError("Text must not be empty")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    if ids.shape[1] < 2:
        raise ValueError("At least two tokens required")
    window = getattr(model.config, "max_position_embeddings", None) or getattr(model.config, "n_positions", 1024)
    if not 0 < stride < window:
        raise ValueError("Stride must be shorter than the context window")
    total_loss, total_tokens, previous_end = 0.0, 0, 0
    with torch.inference_mode():
        for start in range(0, ids.shape[1], stride):
            end = min(start + window, ids.shape[1])
            target_length = end - previous_end
            sample = ids[:, start:end]
            labels = sample.clone()
            labels[:, :-target_length] = -100
            count = int((labels[:, 1:] != -100).sum().item())
            if count:
                loss = float(model(sample, labels=labels).loss.item())
                total_loss += loss * count
                total_tokens += count
            previous_end = end
            if end == ids.shape[1]:
                break
    if not total_tokens:
        raise RuntimeError("No scored tokens")
    return {"model": model_name, "perplexity": math.exp(total_loss / total_tokens), "tokens": total_tokens}
