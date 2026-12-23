"""Llama-style decoder: RMSNorm, rotary positions, SwiGLU, no biases, tied embeddings."""
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .tokenizer import EOS, PAD, VOCAB


@dataclass
class Config:
    vocab: int = VOCAB
    dim: int = 256
    layers: int = 6
    heads: int = 8
    hidden: int = 704
    context: int = 2048  # one phrase for piano and bass needs about 350; the rest is room for more instruments
    dropout: float = 0.1

    def as_dict(self):
        return asdict(self)


def rotary(cfg, device=None):
    size = cfg.dim // cfg.heads
    speed = 1.0 / 10000 ** (torch.arange(0, size, 2, device=device).float() / size)
    angle = torch.outer(torch.arange(cfg.context, device=device).float(), speed)
    return torch.stack([angle.cos(), angle.sin()])


def turn(x, table):
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = table[0], table[1]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2).type_as(x)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads, self.dropout = cfg.heads, cfg.dropout
        self.norm1, self.norm2 = nn.RMSNorm(cfg.dim, eps=1e-6), nn.RMSNorm(cfg.dim, eps=1e-6)
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.gate, self.up = nn.Linear(cfg.dim, cfg.hidden, bias=False), nn.Linear(cfg.dim, cfg.hidden, bias=False)
        self.down = nn.Linear(cfg.hidden, cfg.dim, bias=False)

    def forward(self, x, table):
        q, k, v = self.qkv(self.norm1(x)).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(turn(q, table), turn(k, table), v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        x = x + F.dropout(self.out(y.transpose(1, 2).flatten(2)), self.dropout, self.training)
        h = self.norm2(x)
        return x + F.dropout(self.down(F.silu(self.gate(h)) * self.up(h)), self.dropout, self.training)


class Chordrizzle(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.RMSNorm(cfg.dim, eps=1e-6)
        self.register_buffer("table", rotary(cfg), persistent=False)
        for name, p in self.named_parameters():
            if p.dim() == 2:  # smaller start for the layers that write into the residual stream
                nn.init.normal_(p, 0.0, 0.02 / (2 * cfg.layers) ** 0.5 if name.endswith(("out.weight", "down.weight")) else 0.02)

    def forward(self, ids):
        table = self.table[:, : ids.shape[1]]
        x = F.dropout(self.embed(ids), self.cfg.dropout, self.training)
        for block in self.blocks:
            x = block(x, table)
        return F.linear(self.norm(x), self.embed.weight)

    @torch.no_grad()
    def write(self, prompts, temperature=1.0, top_p=1.0, limit=640, seed=0, between=None):
        """Continue each prompt until EOS. No rule is enforced: broken output stays visible.

        between: called before every step; anything it returns stops the writing (used for heat)."""
        self.eval()
        dev = self.embed.weight.device
        rng = torch.Generator(dev).manual_seed(seed)
        size = torch.tensor([len(p) for p in prompts], device=dev)
        ids = torch.full((len(prompts), min(limit, self.cfg.context)), PAD, device=dev)
        for i, p in enumerate(prompts):
            ids[i, : len(p)] = torch.tensor(p, device=dev)
        done = torch.zeros(len(prompts), dtype=torch.bool, device=dev)
        rows = torch.arange(len(prompts), device=dev)
        while not done.all() and size.max() < ids.shape[1]:
            stop = between() if between else None
            if stop:
                raise RuntimeError(stop)
            with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                logits = self(ids[:, : size.max()])
            p = (logits[rows, size - 1].float() / temperature).softmax(-1)
            if top_p < 1:
                q, order = p.sort(descending=True)
                q[q.cumsum(-1) - q > top_p] = 0
                p = torch.zeros_like(p).scatter(-1, order, q)
            new = torch.multinomial(p, 1, generator=rng)[:, 0]
            ids[rows[~done], size[~done]] = new[~done]
            size += ~done
            done |= new == EOS
        return [ids[i, : size[i]].tolist() for i in range(len(prompts))]


def load(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=True)
    model = Chordrizzle(Config(**saved["config"])).to(device)
    model.load_state_dict(saved["model"])
    return model.eval(), saved
