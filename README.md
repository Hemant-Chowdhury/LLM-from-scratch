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
| `ch06_classification.ipynb` | Spam classifier |

## Folders

- `gptlib/`: the final code. Later notebooks import from here.
- `data/`: the training text and the spam dataset.
- `models/`: model weights. Git ignores this folder, because the files are very large.
- `old_scripts/`: the first version of the code, before the notebooks. It is only for reference.

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Open a notebook in VS Code and select the `.venv` kernel. For the browser, run `.venv/bin/jupyter lab`.

## Rules

- Run the cells from top to bottom.
- If a result is strange, select **Restart Kernel and Run All**.
- After you change a file in `gptlib/`, restart the kernel. The notebook does not see the change before that.
- To train again, set `RETRAIN = True` in chapter 5 or 6. This replaces the saved model.
