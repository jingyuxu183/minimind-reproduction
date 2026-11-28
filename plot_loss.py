"""
Plot MiniMind training loss curves from the training logs.

Usage:
    python plot_loss.py logs/pretrain.log logs/sft.log
    python plot_loss.py logs/pretrain.log --window 50 --out loss_pretrain.png

Each log line looks like:
    Epoch:[1/2](100/39695), loss: 7.5221, logits_loss: ..., lr: 0.00050000, epoch_time: 55.0min

The logged loss is the loss of a single batch, so it is noisy.
The script draws the raw values (light) and a moving average (dark).
"""
import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt

# re.search (not re.match) so stray terminal characters before "Epoch" are ignored
LINE_RE = re.compile(r"Epoch:\[(\d+)/(\d+)\]\((\d+)/(\d+)\),\s*loss:\s*([\d.]+).*?lr:\s*([\d.eE-]+)")


def parse_log(path):
    steps, losses, lrs = [], [], []
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        m = LINE_RE.search(line)
        if not m:
            continue
        epoch, _, step, iters = (int(m.group(i)) for i in range(1, 5))
        steps.append((epoch - 1) * iters + step)  # global step across epochs
        losses.append(float(m.group(5)))
        lrs.append(float(m.group(6)))
    return steps, losses, lrs


def moving_average(values, window):
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def main():
    parser = argparse.ArgumentParser(description="Plot MiniMind loss curves")
    parser.add_argument("logs", nargs="+", help="one or more training log files")
    parser.add_argument("--window", type=int, default=20, help="moving-average window (in logged points)")
    parser.add_argument("--out", default="loss_curves.png", help="output image file")
    args = parser.parse_args()

    fig, axes = plt.subplots(len(args.logs), 1, figsize=(9, 3.6 * len(args.logs)), squeeze=False)
    for ax, log in zip(axes[:, 0], args.logs):
        steps, losses, lrs = parse_log(log)
        if not steps:
            ax.set_title(f"{Path(log).name}: no loss lines found")
            continue
        ax.plot(steps, losses, color="#9DB7D5", linewidth=0.8, label="loss (single batch)")
        ax.plot(steps, moving_average(losses, args.window), color="#1F4E79", linewidth=1.8,
                label=f"moving average ({args.window} points)")
        ax.set_title(Path(log).stem)
        ax.set_xlabel("training step")
        ax.set_ylabel("loss")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right")
        print(f"{log}: {len(steps)} points, first loss {losses[0]:.4f}, last loss {losses[-1]:.4f}")

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
