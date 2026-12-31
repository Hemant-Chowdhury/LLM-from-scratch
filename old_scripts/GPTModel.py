import tiktoken
import torch
from torch import nn
from TransformerBlock import TransformerBlock
from LayerNorm import LayerNorm
from config import GPTConfig, GPT2_SMALL_TRAIN_CONFIG
import utils

class GPTModel(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.emb_dim)
        self.pos_emb = nn.Embedding(cfg.context_length, cfg.emb_dim)
        self.drop_emb = nn.Dropout(cfg.drop_rate)

        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = LayerNorm(cfg.emb_dim)
        self.out_head = nn.Linear(cfg.emb_dim, cfg.vocab_size, bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x) # batch_size, seq_len, vocab_size
        return logits


if __name__ == "__main__":
    tokenizer = tiktoken.get_encoding("gpt2")
    batch = []
    txt1 = "Every effort moves you"
    txt2 = "Every day holds a"
    batch.append(torch.tensor(tokenizer.encode(txt1)))
    batch.append(torch.tensor(tokenizer.encode(txt2)))
    batch = torch.stack(batch, dim=0)
    
    
    torch.manual_seed(123)
    model = GPTModel(GPT2_SMALL_TRAIN_CONFIG)
    out = model(batch)
    print("Input batch:\n", batch)
    print("\nOutput shape:", out.shape)
    print(out)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total number of parameters: {total_params}")
    
    print("Token embedding layer shape:", model.tok_emb.weight.shape)
    print("Output layer shape:", model.out_head.weight.shape)
    
    total_params_gpt2 = (
    total_params - sum(p.numel()
    for p in model.out_head.parameters())
    )
    print(f"Number of trainable parameters "
    f"considering weight tying: {total_params_gpt2:,}"
    )
    
    
    # -- generate texts 
    
    tokenizer = tiktoken.get_encoding("gpt2")
    start_context = "Hello, I am"
    encoded = tokenizer.encode(start_context)
    print("encoded:", encoded)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    print("encoded_tensor.shape:", encoded_tensor.shape)
    
    torch.manual_seed(123)
    model = GPTModel(GPT2_SMALL_TRAIN_CONFIG)
    
    model.eval()
    out = utils.generate_text_simple(model, encoded_tensor, max_new_tokens=6, context_size=GPT2_SMALL_TRAIN_CONFIG.context_length)
    print("Output:", out)
    
    decoded_text = tokenizer.decode(out.squeeze(0).tolist())
    print(decoded_text)