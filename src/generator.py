import torch
from torch import nn

from midi_tokens import EMOTION, VOCAB_SIZE
from music_dataset import CONTEXT


class MusicTransformer(nn.Module):
    def __init__(self, width=192, heads=6, layers=4, dropout=0.2):
        super().__init__()
        self.token = nn.Embedding(VOCAB_SIZE, width)      # what the token is
        self.position = nn.Embedding(CONTEXT, width)      # where it is in the piece
        self.emotion = nn.Embedding(4, width)             # the mood, added to every token
        self.dropout = nn.Dropout(dropout)
        block = nn.TransformerEncoderLayer(
            width, heads, 4 * width, dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, VOCAB_SIZE)        # one score for each possible next token

    def forward(self, x):                                 # x: (batch, tokens)
        n = x.shape[1]
        places = torch.arange(n, device=x.device)
        mood = x[:, :1] - EMOTION                         # the first token: 2-5 becomes 0-3
        h = self.token(x) + self.position(places) + self.emotion(mood)
        mask = nn.Transformer.generate_square_subsequent_mask(n, device=x.device)
        h = self.blocks(self.dropout(h), mask=mask, is_causal=True)
        return self.output(self.norm(h))                  # (batch, tokens, 243)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = MusicTransformer().eval()
    x = torch.randint(6, VOCAB_SIZE, (2, CONTEXT))
    x[:, 0] = EMOTION
    scores = model(x)
    print("input: ", tuple(x.shape))
    print("output:", tuple(scores.shape))
    print("weights:", sum(p.numel() for p in model.parameters()))

    changed = x.clone()
    changed[:, 300] = 6 + (x[:, 300] + 1) % 200           # change one token in the middle
    same = torch.isclose(model(changed), scores, atol=1e-4).all(dim=2).all(dim=0)
    print("guesses before token 300 unchanged:", same[:300].all().item())
    print("guesses from token 300 on changed: ", (~same[300:]).any().item())