"""
Search-intent embeddings with Qwen3-Embedding-0.6B (DivPO's reward and diversity, Slate-DPO's
Method A clustering and intent match scores).

    from embed import Embedder
    emb = Embedder()
    E = emb(["barbie doll", "barbell set"])   # torch float32 (n, 1024) on CPU, unit length: E @ E.T = cosine

Qwen3-Embedding is an instruction-aware decoder: each query is written as "Instruct: <task>\nQuery:<text>",
padded on the left, and the embedding is the last token's hidden state (the only one that has read the whole text).
"""

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

MODEL = "Qwen/Qwen3-Embedding-0.6B"
TASK = "Given a shopping search query, represent what the shopper is looking for"


class Embedder:
    """Callable wrapper around Qwen3-Embedding: texts -> unit-length embeddings (see the module docstring)."""

    def __init__(self, model=MODEL, task=TASK, batch=512):
        """Load the model in bf16 on the GPU; `task` is the instruction prepended to every text."""
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        self.model = AutoModel.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda").eval()
        self.task = task
        self.batch = batch

    @torch.no_grad()
    def __call__(self, texts, progress=False):
        """Embed `texts` in batches -> float32 tensor (n, dim) on the CPU, rows normalised to length 1."""
        out = []

        for i in tqdm(range(0, len(texts), self.batch), disable=not progress, desc="embed"):
            chunk = [f"Instruct: {self.task}\nQuery:{t}" for t in texts[i:i + self.batch]]
            enc = self.tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=64).to("cuda")

            last = self.model(**enc).last_hidden_state[:, -1]      # left padding: position -1 is every row's last token
            out.append(F.normalize(last.float(), dim=-1).cpu())

        return torch.cat(out)
