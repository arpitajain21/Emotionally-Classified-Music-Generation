import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from generator import MusicTransformer
from midi_tokens import PAD
from music_dataset import load_clips, make_batch

STEPS = 4000
CHECK_EVERY = 200
BATCH = 32
MAX_LR = 0.001


def get_loss(model, x, y, loss_fn, device):
    x, y = x.to(device), y.to(device)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        scores = model(x)                                # (batch, tokens, 243)
    return loss_fn(scores.float().flatten(0, 1), y.flatten())


def check(model, batches, loss_fn, device):
    model.eval()
    with torch.no_grad():
        losses = [get_loss(model, x, y, loss_fn, device).item() for x, y in batches]
    model.train()
    return sum(losses) / len(losses)


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("training on", device)

    train, val = load_clips()
    rng = np.random.default_rng(0)
    val_rng = np.random.default_rng(1)
    val_batches = [make_batch(val, BATCH, val_rng, move=False) for _ in range(6)]

    model = MusicTransformer().to(device)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)
    optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=MAX_LR, total_steps=STEPS, pct_start=0.1)
    print(f"before training  val {check(model, val_batches, loss_fn, device):.3f}")

    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    best, recent, history, start = float("inf"), [], [], time.time()
    for step in range(1, STEPS + 1):
        x, y = make_batch(train, BATCH, rng)
        loss = get_loss(model, x, y, loss_fn, device)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        recent.append(loss.item())

        if step % CHECK_EVERY == 0:
            train_loss = sum(recent) / len(recent)
            val_loss = check(model, val_batches, loss_fn, device)
            history.append((step, train_loss, val_loss))
            recent = []
            saved = ""
            if val_loss < best:
                best, saved = val_loss, "saved"
                torch.save(model.state_dict(), "models/music_generator.pt")
            minutes = (time.time() - start) / 60
            print(f"step {step}  train {train_loss:.3f}  val {val_loss:.3f}  {minutes:.1f} min  {saved}")

    steps, train_losses, val_losses = zip(*history)
    plt.plot(steps, train_losses, label="training songs")
    plt.plot(steps, val_losses, label="validation songs")
    plt.xlabel("step")
    plt.ylabel("cross-entropy loss")
    plt.legend()
    plt.savefig("results/generator_curve.png")
    print(f"best val {best:.3f}")


if __name__ == "__main__":
    main()