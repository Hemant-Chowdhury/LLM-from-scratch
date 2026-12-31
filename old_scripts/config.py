from dataclasses import dataclass, replace


@dataclass(frozen=True)
class GPTConfig:
    """GPT model settings. The default values agree with the pretrained GPT-2 weights from OpenAI."""
    model_name: str             # Model name, for example "gpt2-small"
    model_size: str             # Size name in the OpenAI download, for example "124M"
    emb_dim: int                # Embedding dimension
    n_heads: int                # Number of attention heads
    n_layers: int               # Number of layers
    vocab_size: int = 50257     # Vocabulary size
    context_length: int = 1024  # Context length
    drop_rate: float = 0.0      # Dropout rate
    qkv_bias: bool = True       # Query-Key-Value bias


# Use these to load the pretrained weights
GPT2_SMALL_CONFIG = GPTConfig(model_name="gpt2-small", model_size="124M", emb_dim=768, n_heads=12, n_layers=12)
GPT2_MEDIUM_CONFIG = GPTConfig(model_name="gpt2-medium", model_size="355M", emb_dim=1024, n_heads=16, n_layers=24)
GPT2_LARGE_CONFIG = GPTConfig(model_name="gpt2-large", model_size="774M", emb_dim=1280, n_heads=20, n_layers=36)
GPT2_XL_CONFIG = GPTConfig(model_name="gpt2-xl", model_size="1558M", emb_dim=1600, n_heads=25, n_layers=48)

# Use this to train the 124M model from zero on a local machine
GPT2_SMALL_TRAIN_CONFIG = replace(GPT2_SMALL_CONFIG, context_length=256, drop_rate=0.1, qkv_bias=False)
