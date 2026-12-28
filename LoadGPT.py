from gpt_download import download_and_load_gpt2
from config import GPT2_SMALL_CONFIG, GPT2_MEDIUM_CONFIG, GPT2_SMALL_TRAIN_CONFIG
from GPTModel import GPTModel
import torch
import numpy as np
from utils import *
import tiktoken
from encoding_dataloader import create_dataloader_v1


def assign(left, right):
    if left.shape != right.shape:
       raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right))

def load_weights_into_gpt(gpt, params):
    # Load base embeddings
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params['wpe'])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params['wte'])
    
    # Iterate through each transformer block
    for b in range(len(params["blocks"])):
        # Split the combined attention weights 
        q_w, k_w, v_w = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["w"], 3, axis=-1
        )
        gpt.trf_blocks[b].attn.W_query.weight = assign(
            gpt.trf_blocks[b].attn.W_query.weight, q_w.T)
        gpt.trf_blocks[b].attn.W_key.weight = assign(
            gpt.trf_blocks[b].attn.W_key.weight, k_w.T)
        gpt.trf_blocks[b].attn.W_value.weight = assign(
            gpt.trf_blocks[b].attn.W_value.weight, v_w.T)
        
        # Split the combined attention biases
        q_b, k_b, v_b = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["b"], 3, axis=-1
        )
        gpt.trf_blocks[b].attn.W_query.bias = assign(
            gpt.trf_blocks[b].attn.W_query.bias, q_b)
        gpt.trf_blocks[b].attn.W_key.bias = assign(
            gpt.trf_blocks[b].attn.W_key.bias, k_b)
        gpt.trf_blocks[b].attn.W_value.bias = assign(
            gpt.trf_blocks[b].attn.W_value.bias, v_b)
        
        # Output projection in attention
        gpt.trf_blocks[b].attn.out_proj.weight = assign(
            gpt.trf_blocks[b].attn.out_proj.weight,
            params["blocks"][b]["attn"]["c_proj"]["w"].T)
        gpt.trf_blocks[b].attn.out_proj.bias = assign(
            gpt.trf_blocks[b].attn.out_proj.bias,
            params["blocks"][b]["attn"]["c_proj"]["b"])
        
        # Feed-Forward Network (MLP) layers
        gpt.trf_blocks[b].ff.layers[0].weight = assign(
            gpt.trf_blocks[b].ff.layers[0].weight,
            params["blocks"][b]["mlp"]["c_fc"]["w"].T)
        gpt.trf_blocks[b].ff.layers[0].bias = assign(
            gpt.trf_blocks[b].ff.layers[0].bias,
            params["blocks"][b]["mlp"]["c_fc"]["b"])
        gpt.trf_blocks[b].ff.layers[2].weight = assign(
            gpt.trf_blocks[b].ff.layers[2].weight,
            params["blocks"][b]["mlp"]["c_proj"]["w"].T)
        gpt.trf_blocks[b].ff.layers[2].bias = assign(
            gpt.trf_blocks[b].ff.layers[2].bias,
            params["blocks"][b]["mlp"]["c_proj"]["b"])
        
        # Layer Normalization 1 (Pre-Attention)
        gpt.trf_blocks[b].layerNorm1.scale = assign(
            gpt.trf_blocks[b].layerNorm1.scale,
            params["blocks"][b]["ln_1"]["g"])
        gpt.trf_blocks[b].layerNorm1.shift = assign(
            gpt.trf_blocks[b].layerNorm1.shift,
            params["blocks"][b]["ln_1"]["b"])
        
        # Layer Normalization 2 (Pre-FFN)
        gpt.trf_blocks[b].layerNorm2.scale = assign(
            gpt.trf_blocks[b].layerNorm2.scale,
            params["blocks"][b]["ln_2"]["g"])
        gpt.trf_blocks[b].layerNorm2.shift = assign(
            gpt.trf_blocks[b].layerNorm2.shift,
            params["blocks"][b]["ln_2"]["b"])
            
    # Final Layer Normalization and Output Head
    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])


if __name__ == "__main__":
    settings, params = download_and_load_gpt2(
        model_size=GPT2_SMALL_CONFIG.model_size, models_dir="gpt2"
    )

    print("Settings:", settings)
    print("Parameter dictionary keys:", params.keys())

    print(params["wte"])
    print("Token embedding weight tensor dimensions:", params["wte"].shape) # type: ignore

    gpt = GPTModel(GPT2_SMALL_CONFIG)
    gpt.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    load_weights_into_gpt(gpt, params)
    gpt.to(device)
    tokenizer = tiktoken.get_encoding("gpt2")

    torch.manual_seed(123)
    token_ids = generate(
        model=gpt,
        idx=text_to_token_ids("Every effort moves you", tokenizer).to(device),
        max_new_tokens=25,
        context_size=GPT2_SMALL_CONFIG.context_length,
        top_k=50,
        temperature=1.5
    )
    print("Output text:\n", token_ids_to_text(token_ids, tokenizer))

    # --Exercise 5.5, calculate training and validation set losses from the loaded pretrained weights from openAI

    file_path = "the-verdict.txt"
    with open(file_path, "r", encoding="utf-8") as file:
        text_data = file.read()

    train_ratio = 0.90
    total_chars = len(text_data)
    split_idx = int(train_ratio * total_chars)
    training_txt = text_data[:split_idx]
    verification_txt = text_data[split_idx:]
    context_len = GPT2_SMALL_TRAIN_CONFIG.context_length

    torch.manual_seed(123)

    train_loader = create_dataloader_v1(
        training_txt, 
        batch_size=2, 
        max_length=context_len, 
        stride=context_len, 
        drop_last=True, 
        shuffle=True,
        num_workers=0
    )

    val_loader = create_dataloader_v1(
        verification_txt,
        batch_size=2, 
        max_length=context_len,
        stride=context_len,
        drop_last=False,
        shuffle=False,
        num_workers=0
    )

    torch.manual_seed(123) # For reproducibility due to the shuffling in the data loader
    train_loss, val_loss = evaluate_model(gpt, train_loader, val_loader, device, eval_batches=None)
    print(f"Training loss for pretrained gpt2: {train_loss:.3f}")
    print(f"Validation loss for pretrained gpt2: {val_loss:.3f}")

    # -- loading larger gpt2 model
    settings, params = download_and_load_gpt2(model_size=GPT2_MEDIUM_CONFIG.model_size, models_dir="gpt2")
    gpt = GPTModel(GPT2_MEDIUM_CONFIG)
    gpt.eval()
    load_weights_into_gpt(gpt, params)

    torch.manual_seed(123)
    token_ids = generate(gpt, 
             idx=text_to_token_ids("Every effort moves you", tokenizer), 
             max_new_tokens=25, 
             temperature=1.5, 
             top_k=50, 
             context_size=GPT2_MEDIUM_CONFIG.context_length
            )
    print("Output text from GPT2 355M parameters:\n", token_ids_to_text(token_ids, tokenizer))
