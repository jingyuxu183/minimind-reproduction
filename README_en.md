# MiniMind Reproduction: Training a Small LLM from Scratch

[中文](README.md) | English

A personal learning project. I reproduced the open-source [MiniMind](https://github.com/jingyaogong/minimind) pipeline end-to-end on a single rented GPU (tokenized data → pretraining → supervised fine-tuning → evaluation) to understand how each training stage changes a language model's behavior.

**Scope:** This is a reproduction, not original research. The model architecture, training code, tokenizer and datasets all come from [jingyaogong/minimind](https://github.com/jingyaogong/minimind) (Apache-2.0). I ran the training with the default settings and did not modify the model or the training code.

## Setup

| Item | Details |
|---|---|
| Hardware | 1 × NVIDIA RTX 4090 (24 GB), rented on AutoDL |
| Software | Python 3.12, PyTorch 2.8 (CUDA 12.8), transformers 4.57 |
| Model | MiniMind-3: 63.9M parameters, 8 Transformer layers, hidden size 768, vocabulary size 6,400 |
| Data | `pretrain_t2t_mini.jsonl` (1.2 GB) and `sft_t2t_mini.jsonl` (1.6 GB) from the MiniMind dataset on ModelScope |
| Cost | About ¥15 in GPU rental. About ¥5 of this was idle time after an automatic shutdown failed; the training itself would have cost about ¥10. |

## Training runs

Both stages used the default hyperparameters of the training scripts.

| Stage | Starting point | Samples | Epochs | Wall-clock time |
|---|---|---|---|---|
| Pretraining | Random initialization | ~1.27M | 2 | ~1 h 45 min |
| Supervised fine-tuning (SFT) | Pretrained weights | ~0.91M | 2 | ~3 h 06 min |

![Loss curves of both stages](loss_curves.png)

The light line is the single-batch loss logged every 100 steps; the dark line is a moving average. Pretraining loss fell quickly from 7.52 at step 100 to about 2.5 within the first 10,000 steps, then decreased slowly; the last 50 logged points average about 1.89. SFT started from the pretrained weights, and its loss went from about 2.1 to an average of about 1.52 over the last 50 logged points. The two stages compute loss over different tokens (SFT counts only the assistant's replies), so their values are not directly comparable. Generated with `python plot_loss.py logs/pretrain.log logs/sft.log`.

## What I observed

I asked both models the same eight built-in test questions. Full outputs are in [`results/`](results/).

| Behavior | Pretrained model | SFT model |
|---|---|---|
| Response mode | Continues the prompt as unfinished text (often starts with "？" or "。") | Answers the question directly |
| Stopping | Keeps going after the answer and invents a new question | Stops after answering |
| Identity | Confused self-reference | "I am MiniMind, an efficient small-parameter AI model" (learned from the SFT data) |
| Formatting | Simple numbered lists | Headings, bold text, bullet points and a summary |
| Factual accuracy | Frequent errors (e.g., calls Peking duck a Sichuan dish) | Still frequent errors (e.g., mentions CRISPR-Cas9 when explaining photosynthesis) |
| Repetition | Repeats phrases | Still repeats; "What is 1+1?" falls into an endless loop |

## Takeaways

1. **Pretraining teaches language patterns, not answering.** The pretrained model writes fluent Chinese but treats a question as text to continue.
2. **Data format shapes behavior.** The pretraining samples concatenate several Q&A pairs without separators, and the pretrained model reproduces this by inventing follow-up questions.
3. **SFT changes *how* the model answers more than *what* it knows.** It fixed the response format, stopping behavior and identity, but did not fix factual errors.
4. **Knowledge is limited by model size and pretraining data.** A 64M-parameter model trained on 1.2 GB of text learns style and structure but retains few reliable facts.
5. **The training objective rewards plausibility, not truth.** The model learns which next token is likely in context, which explains confident but wrong answers (hallucinations). More polished formatting after SFT makes these errors harder to notice.

## Issues I ran into

- Training logs appeared with a long delay when piped to `tee` → fixed by running Python with `-u` (unbuffered output).
- `tmux` was not installed on the image, and the JupyterLab web terminal intercepted the `Ctrl+B` shortcut → installed tmux and detached with `tmux detach-client`.
- An automatic shutdown script failed inside the container → switched to the platform's scheduled-shutdown feature.

## Repository contents

```
README.md        Summary (Chinese)
README_en.md     Summary (English)
NOTES.md         Detailed step-by-step log in Chinese (commands, parameters, timeline, observations)
plot_loss.py     Plots loss curves from the training logs
loss_curves.png  Loss curves of both stages
logs/            Training logs (pretrain.log, sft.log)
results/         Raw evaluation outputs of the pretrained and SFT models
```

Model weights (about 132 MB each) are not included because they exceed GitHub's 100 MB file-size limit.

## Next steps

- LoRA fine-tuning with a small self-prepared dataset to give the model a new identity and response style (a Japan solo-travel assistant)
- Testing how decoding settings such as `repetition_penalty` and `temperature` affect repetition

## Acknowledgements and AI assistance

- Training code, model and datasets: [jingyaogong/minimind](https://github.com/jingyaogong/minimind)
- I used Claude (an AI assistant) for step-by-step guidance, explanations of the underlying concepts and troubleshooting. I ran all commands and recorded all observations myself.
