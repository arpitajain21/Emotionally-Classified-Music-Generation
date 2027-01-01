from pathlib import Path

import numpy as np
import torch

from midi_tokens import EMOTION, END, LENGTH, PAD, PITCH, midi_to_tokens

CONTEXT = 512    # how many tokens the model sees at once


def load_clips(folder="EMOPIA_1.0/midis"):
    paths = sorted(Path(folder).glob("*.mid"), key=lambda p: p.name)
    songs = [p.stem[3:].rsplit("_", 1)[0] for p in paths]      # Q1_abc_2 -> abc

    names = sorted(set(songs))
    np.random.default_rng(0).shuffle(names)
    val_songs = set(names[:len(names) // 10])                  # 10% of the songs

    train, val = [], []
    for path, song in zip(paths, songs):
        emotion = EMOTION + int(path.stem[1]) - 1              # Q1 -> 2, ..., Q4 -> 5
        clip = (emotion, midi_to_tokens(path) + [END])
        if song in val_songs:
            val.append(clip)
        else:
            train.append(clip)
    return train, val


def change_key(tokens, shift):
    is_pitch = [PITCH <= t < LENGTH for t in tokens]
    keys = [t for t, p in zip(tokens, is_pitch) if p]
    if min(keys) + shift < PITCH or max(keys) + shift >= LENGTH:
        return tokens                                          # would fall off the piano
    return [t + shift if p else t for t, p in zip(tokens, is_pitch)]


def make_batch(clips, size, rng, move=True):
    rows = []
    for i in rng.integers(len(clips), size=size):
        emotion, tokens = clips[i]
        last_start = max(0, len(tokens) - CONTEXT) // 4
        start = 4 * rng.integers(last_start + 1)               # start at a whole note
        piece = tokens[start:start + CONTEXT]
        if move:
            piece = change_key(piece, rng.integers(-5, 7))
        row = [emotion] + piece
        rows.append(row + [PAD] * (CONTEXT + 1 - len(row)))
    rows = torch.tensor(np.array(rows))
    return rows[:, :-1], rows[:, 1:]                           # input, next-token answer


if __name__ == "__main__":
    train, val = load_clips()
    print("train clips:", len(train), " val clips:", len(val))
    for q in range(4):
        print(f"Q{q + 1}:", sum(e == EMOTION + q for e, _ in train), "train clips")
    x, y = make_batch(train, 32, np.random.default_rng(0))
    print("batch:", tuple(x.shape), tuple(y.shape))
    print("input: ", x[0, :9].tolist())
    print("answer:", y[0, :9].tolist())