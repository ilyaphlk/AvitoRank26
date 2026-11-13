"""Listwise neural ranker: candidates attend over the user's recent history, then over each other."""

import numpy as np
import torch
from torch import nn

from ranker.nn.config import NNModelConfig
from ranker.nn.data import FeedData

N_CATEGORIES, N_TYPES, N_SOURCES = 64, 16, 32  # code ranges 0..53, 0..10, 0..30 (0 = unknown)


def collate(data: FeedData, feeds: np.ndarray) -> dict[str, torch.Tensor]:
    """Batch of feeds (indices into data), candidates padded to the longest feed in the batch."""
    a, offsets = data.arrays, data.arrays["offsets"]
    sizes = offsets[feeds + 1] - offsets[feeds]
    width = int(sizes.max())
    rows = np.full((len(feeds), width), -1, dtype=np.int64)
    for i, (start, size) in enumerate(zip(offsets[feeds], sizes)):
        rows[i, :size] = np.arange(start, start + size)
    valid = rows >= 0
    take = np.where(valid, rows, 0)
    floats = np.concatenate([a["floats"][take], a["has_embedding"][take][..., None].astype(np.float32)], axis=-1)
    return {
        "embedding": torch.from_numpy(a["embedding"][take]),
        "floats": torch.from_numpy(floats),
        "category": torch.from_numpy(a["category"][take].astype(np.int64)),
        "valid": torch.from_numpy(valid),
        "target": torch.from_numpy(a["target"][take].astype(np.float32) * valid),
        "user": torch.from_numpy(np.ascontiguousarray(a["user"][feeds])),
        "history_embedding": torch.from_numpy(np.ascontiguousarray(a["history_embedding"][feeds])),
        "history_category": torch.from_numpy(a["history_category"][feeds].astype(np.int64)),
        "history_type": torch.from_numpy(a["history_type"][feeds].astype(np.int64)),
        "history_source": torch.from_numpy(a["history_source"][feeds].astype(np.int64)),
        "history_valid": torch.from_numpy(a["history_valid"][feeds].astype(bool)),
        "rows": torch.from_numpy(rows),  # candidate row in data per position (-1 = padding)
    }


def size_bucketed_batches(sizes: np.ndarray, batch_size: int, rng: np.random.Generator | None,
                          chunk_batches: int = 50) -> list[np.ndarray]:
    """Batches of feed indices with similar candidate counts, so little compute goes to padding (4x faster on
    the dev data: candidates are padded to the largest feed of a batch, ~3x the mean feed without bucketing).
    With rng: shuffle, sort within chunks of `chunk_batches` batches by size, then shuffle the batch order.
    Without rng (prediction): all feeds sorted by size."""
    if rng is None:
        order = np.argsort(sizes, kind="stable")
        return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    order = rng.permutation(len(sizes))
    batches = []
    step = batch_size * chunk_batches
    for start in range(0, len(order), step):
        chunk = order[start : start + step]
        chunk = chunk[np.argsort(sizes[chunk], kind="stable")]
        batches += [chunk[i : i + batch_size] for i in range(0, len(chunk), batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]


def encoder(width: int, heads: int, layers: int, dropout: float) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout, batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


N_SIMILARITIES = 5


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def similarities(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """[feeds, candidates, 5] cosines: to the user embedding; max over the newest 5 / all history items; mean over
    history items; max over history items in the candidate's category (0 where nothing qualifies)."""
    candidate = unit(batch["embedding"].float())
    history = unit(batch["history_embedding"].float())
    user = unit(batch["user"].float())
    has_history = batch["history_valid"] & (batch["history_embedding"] != 0).any(-1)  # [F, H]
    sims = torch.einsum("fcd,fhd->fch", candidate, history)  # [F, C, H]
    neg = torch.finfo(sims.dtype).min

    def masked_max(mask: torch.Tensor) -> torch.Tensor:
        best = sims.masked_fill(~mask, neg).max(dim=-1).values
        return torch.where(mask.any(-1), best, torch.zeros_like(best))

    newest5 = has_history & (torch.cumsum(has_history.int(), dim=1) <= 5)
    count = has_history.sum(-1, keepdim=True).clamp(min=1)
    same_category = (batch["category"][:, :, None] == batch["history_category"][:, None, :]) & has_history[:, None]
    return torch.stack([
        (candidate * user[:, None]).sum(-1),
        masked_max(newest5[:, None].expand_as(sims)),
        masked_max(has_history[:, None].expand_as(sims)),
        (sims * has_history[:, None]).sum(-1) / count,
        masked_max(same_category),
    ], dim=-1)


class Ranker(nn.Module):
    def __init__(self, config: NNModelConfig, history_length: int):
        super().__init__()
        self.config = config
        w = config.width
        self.item = nn.Linear(128, w)  # shared by candidates and history: same space for both
        self.category = nn.Embedding(N_CATEGORIES, w)
        self.candidate_floats = nn.Linear(6, w)  # f1-f5 + has-embedding flag
        self.event_type = nn.Embedding(N_TYPES, w)
        self.event_source = nn.Embedding(N_SOURCES, w)
        self.position = nn.Embedding(history_length, w)
        self.user = nn.Linear(128, w)
        self.history = encoder(w, config.heads, config.history_layers, config.dropout)
        self.cross = nn.MultiheadAttention(w, config.heads, dropout=config.dropout, batch_first=True)
        self.candidates = encoder(w, config.heads, config.candidate_layers, config.dropout)
        extra = N_SIMILARITIES if config.similarity_features else 0
        if extra:
            self.similarity = nn.Linear(extra, w)
        self.score = nn.Sequential(nn.Linear(3 * w + extra, w), nn.GELU(), nn.Linear(w, 1))
        if config.embedding_init_std is not None:
            for table in (self.category, self.event_type, self.event_source, self.position):
                nn.init.normal_(table.weight, std=config.embedding_init_std)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Scores [feeds, candidates]; padded positions get -inf."""
        scale = self.config.input_scale
        candidates = (
            self.item(batch["embedding"].float() * scale)
            + self.category(batch["category"])
            + self.candidate_floats(batch["floats"])
        )
        sims = similarities(batch) if self.config.similarity_features else None
        if sims is not None:
            candidates = candidates + self.similarity(sims)
        positions = torch.arange(batch["history_type"].shape[1], device=candidates.device)
        history = (
            self.item(batch["history_embedding"].float() * scale)
            + self.category(batch["history_category"])
            + self.event_type(batch["history_type"])
            + self.event_source(batch["history_source"])
            + self.position(positions)[None]
        )
        # The user token keeps at least one valid key, so feeds with an empty history still attend to something.
        user = self.user(batch["user"].float() * scale)[:, None]
        history = torch.cat([user, history], dim=1)
        history_pad = ~torch.cat([torch.ones_like(batch["history_valid"][:, :1]), batch["history_valid"]], dim=1)
        history = self.history(history, src_key_padding_mask=history_pad)
        attended, _ = self.cross(candidates, history, history, key_padding_mask=history_pad, need_weights=False)
        context = self.candidates(candidates + attended, src_key_padding_mask=~batch["valid"])
        head = [context, attended, candidates * user] + ([sims] if sims is not None else [])
        scores = self.score(torch.cat(head, dim=-1)).squeeze(-1)
        return scores.masked_fill(~batch["valid"], float("-inf"))


def listwise_loss(scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Softmax cross-entropy over each feed's candidates, averaged over the feed's positives, then feeds."""
    log_p = torch.log_softmax(scores, dim=1).masked_fill(target == 0, 0.0)
    positives = target.sum(dim=1)
    per_feed = -(log_p * target).sum(dim=1) / positives.clamp(min=1)
    return per_feed[positives > 0].mean()
