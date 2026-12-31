import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_hat + self.beta


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, t):
        B, T, _ = t.shape
        return t.reshape(B, T, self.n_heads, self.d_k).transpose(1, 2)

    def merge_heads(self, t):
        B, _, T, _ = t.shape
        return t.transpose(1, 2).reshape(B, T, self.n_heads * self.d_k)

    def forward(self, x):
        q = self.split_heads(self.w_q(x))
        k = self.split_heads(self.w_k(x))
        v = self.split_heads(self.w_v(x))

        score = q @ k.transpose(2, 3) / self.d_k ** 0.5
        ratio = self.dropout(torch.softmax(score, dim=-1))

        out = self.merge_heads(ratio @ v)
        return self.w_o(out)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = LayerNorm(d_model)

        self.linear1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = LayerNorm(d_model)

    def forward(self, x):
        out = self.dropout1(self.attn(x))
        x = self.norm1(x + out)

        ff = self.linear1(x)
        ff = self.act(ff)
        ff = self.dropout(ff)
        ff = self.linear2(ff)
        ff = self.dropout2(ff)
        return self.norm2(x + ff)


def moving_average_baseline(x):
    return x.mean(dim=1) - x[:, -1, :]


class ITransformer(nn.Module):
    def __init__(self, window=10, n_channels=10, d_model=128, n_heads=8,
                 d_ff=128, e_layers=2, dropout=0.1, out_scale=1.0):
        super().__init__()
        self.out_scale = out_scale
        self.embed = nn.Linear(window, d_model)
        self.ch_id = nn.Parameter(torch.zeros(n_channels, d_model))
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(e_layers)]
        )
        self.norm = LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        baseline = moving_average_baseline(x) * self.out_scale

        tokens = x.transpose(1, 2)
        tokens = self.embed(tokens) + self.ch_id
        tokens = self.dropout(tokens)

        for layer in self.encoder:
            tokens = layer(tokens)

        correction = self.head(self.norm(tokens)).squeeze(-1)
        return baseline + correction
