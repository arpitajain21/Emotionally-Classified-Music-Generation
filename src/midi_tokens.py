from pathlib import Path

import pretty_midi

# Each note becomes 4 tokens: GAP, PITCH, LENGTH, LOUDNESS
GAP_STEP = 0.02      # seconds
LENGTH_STEP = 0.1    # seconds
N_GAPS = 101         # 0 to 2 seconds of waiting
N_PITCHES = 88       # the 88 piano keys
N_LENGTHS = 40       # 0.1 to 4 seconds
N_LOUDNESS = 8       # very soft to very loud

# Every token gets its own number
PAD, END = 0, 1
EMOTION = 2                          # 2, 3, 4, 5 = Q1, Q2, Q3, Q4
GAP = 6                              # 6 to 106
PITCH = GAP + N_GAPS                 # 107 to 194
LENGTH = PITCH + N_PITCHES           # 195 to 234
LOUDNESS = LENGTH + N_LENGTHS        # 235 to 242
VOCAB_SIZE = LOUDNESS + N_LOUDNESS   # 243


def midi_to_tokens(path):
    midi = pretty_midi.PrettyMIDI(str(path))
    notes = sorted(midi.instruments[0].notes, key=lambda n: (round(n.start / GAP_STEP), n.pitch))
    tokens = []
    previous = round(notes[0].start / GAP_STEP)
    for note in notes:
        start = round(note.start / GAP_STEP)
        gap = min(start - previous, N_GAPS - 1)
        length = round((note.end - note.start) / LENGTH_STEP)
        length = min(max(length, 1), N_LENGTHS)
        tokens += [
            GAP + gap,
            PITCH + note.pitch - 21,
            LENGTH + length - 1,
            LOUDNESS + note.velocity // 16,
        ]
        previous = start
    return tokens


def tokens_to_midi(tokens):
    piano = pretty_midi.Instrument(program=0)
    time = 0
    last = {}                        # the latest note played on each key
    for i in range(0, len(tokens) - 3, 4):
        gap, pitch, length, loudness = tokens[i:i + 4]
        time += (gap - GAP) * GAP_STEP
        key = pitch - PITCH + 21
        if key in last:              # a key must be released before it is played again
            last[key].end = min(last[key].end, time)
        last[key] = pretty_midi.Note(
            velocity=(loudness - LOUDNESS) * 16 + 8,
            pitch=key,
            start=time,
            end=time + (length - LENGTH + 1) * LENGTH_STEP,
        )
        piano.notes.append(last[key])
    midi = pretty_midi.PrettyMIDI()
    midi.instruments.append(piano)
    return midi


if __name__ == "__main__":
    path = sorted(Path("EMOPIA_1.0/midis").glob("Q1*.mid"))[0]
    tokens = midi_to_tokens(path)
    print(path.name)
    print("notes:", len(tokens) // 4, " tokens:", len(tokens), " vocabulary:", VOCAB_SIZE)
    print("first 3 notes:", tokens[:12])
    tokens_to_midi(tokens).write("rebuilt.mid")
    print("saved rebuilt.mid")