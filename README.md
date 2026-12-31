# Build a Large Language Model from Scratch

My notes and code for the book by Sebastian Raschka.
The official code is at <https://github.com/rasbt/LLMs-from-scratch>.

## Read the notebooks in this order

| Notebook | Contents |
|---|---|
| `appendix_a_pytorch.ipynb` | PyTorch basics: tensors, gradients, training loop |
| `ch02_text_data.ipynb` | Tokens, data loader, embeddings |
| `ch03_attention.ipynb` | Self-attention, causal attention, multi-head attention |
| `ch04_gpt_model.ipynb` | The GPT model and its parts |
| `ch05_pretraining.ipynb` | Loss, training, pretrained GPT-2 weights |
| `ch06_classification.ipynb` | Spam classifier, then the same task with LoRA (appendix E of the book) |
| `ch07_follow_instructions.ipynb` | Instruction fine-tuning: prompt format, padding of batches, training, scores from a local model |
| `ch07_follow_instructions_colab.ipynb` | The same chapter for Google Colab. It copies `gptlib` from GitHub |

## Folders

- `gptlib/`: the final code. Later notebooks import from here.
- `data/`: the training text, the spam dataset, and the instruction dataset.
- `images/`: the pictures in the notebooks.
- `models/`: model weights. Git ignores this folder, because the files are very large.

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Open a notebook in VS Code and select the `.venv` kernel. For the browser, run `.venv/bin/jupyter lab`.
