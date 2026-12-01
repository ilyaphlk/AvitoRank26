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
    batch = {
        "embedding": torch.from_numpy(a["embedding"][take]),
        "floats": torch.from_numpy(floats),
        "category": torch.from_numpy(a["category"][take].astype(np.int64)),
        "valid": torch.from_numpy(valid),
        "target": torch.from_numpy(a["target"][take].astype(np.float32) * valid),
        "user": torch.from_numpy(np.ascontiguousarray(a["user"][feeds])),
        "rows": torch.from_numpy(rows),  # candidate row in data per position (-1 = padding)
    }
    if "history_embedding" in a:  # left out when loaded with with_history=False
        batch |= {
            "history_embedding": torch.from_numpy(np.ascontiguousarray(a["history_embedding"][feeds])),
            "history_category": torch.from_numpy(a["history_category"][feeds].astype(np.int64)),
            "history_type": torch.from_numpy(a["history_type"][feeds].astype(np.int64)),
            "history_source": torch.from_numpy(a["history_source"][feeds].astype(np.int64)),
            "history_valid": torch.from_numpy(a["history_valid"][feeds].astype(bool)),
        }
    if "tabular" in a:
        batch["tabular"] = torch.from_numpy(a["tabular"][take].astype(np.float32, copy=False))
    return batch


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


def n_batches(n_feeds: int, batch_size: int, chunk_batches: int = 50) -> int:
    """len(size_bucketed_batches(...)) for n_feeds feeds, without the sizes (for schedules over unloaded chunks)."""
    step = batch_size * chunk_batches
    return (n_feeds // step) * chunk_batches + -(-(n_feeds % step) // batch_size)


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
    def __init__(self, config: NNModelConfig, history_length: int, n_tabular: int = 0):
        super().__init__()
        self.config = config
        w = config.width
        self.item = nn.Linear(128, w)  # shared by candidates and history: same space for both
        self.category = nn.Embedding(N_CATEGORIES, w)
        self.candidate_floats = nn.Linear(6, w)  # f1-f5 + has-embedding flag
        if n_tabular:  # tabular features: into the candidate token, and into the score head
            self.normalize = Normalizer(n_tabular)
            self.tabular = nn.Linear(2 * n_tabular, w)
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
        head = 3 * w + extra + 2 * n_tabular
        if config.cross_head:
            self.cross_head = nn.ModuleList(CrossLayer(head) for _ in range(config.cross_layers))
        self.score = nn.Sequential(nn.Linear(head, w), nn.GELU(), nn.Linear(w, 1))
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
        tabular = self.normalize(batch["tabular"]) if hasattr(self, "normalize") else None
        if tabular is not None:
            candidates = candidates + self.tabular(tabular)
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
        head = [context, attended, candidates * user] + [x for x in (sims, tabular) if x is not None]
        x0 = x = torch.cat(head, dim=-1)
        for layer in getattr(self, "cross_head", []):
            x = layer(x0, x)
        scores = self.score(x).squeeze(-1)
        return scores.masked_fill(~batch["valid"], float("-inf"))


class Normalizer(nn.Module):
    """Tabular features -> [standardized values, missing flags]. Count-like columns (non-negative, max > 2 on
    train) get log1p; values are clipped to the train 0.1-99.9 percentiles, then standardized; missing values
    become 0 with flag 1. Statistics are buffers, so they are saved with the model."""

    def __init__(self, n: int):
        super().__init__()
        for name in ("log", "lo", "hi", "mean", "std"):
            self.register_buffer(name, torch.zeros(n) if name != "log" else torch.zeros(n, dtype=torch.bool))

    def fit(self, values: np.ndarray, sample: int = 1_000_000, seed: int = 0) -> None:
        rows = np.random.default_rng(seed).choice(len(values), min(sample, len(values)), replace=False)
        x = torch.from_numpy(np.asarray(values[np.sort(rows)], dtype=np.float32))
        present = ~torch.isnan(x)
        any_present = present.any(0)
        lo = torch.where(present, x, torch.inf).min(0).values
        hi = torch.where(present, x, -torch.inf).max(0).values
        # Computed on CPU with local tensors, then copied into the buffers (which may live on a GPU).
        log = any_present & (lo >= 0) & (hi > 2)
        x = torch.where(log, torch.log1p(x.clamp(min=0)), x)
        q = torch.from_numpy(np.nanpercentile(x.numpy(), [0.1, 99.9], axis=0).astype(np.float32)).nan_to_num(0.0)
        x = x.clamp(q[0], q[1])
        count = present.sum(0).clamp(min=1)
        mean = torch.where(present, x, 0).sum(0) / count
        std = (torch.where(present, (x - mean) ** 2, 0).sum(0) / count).sqrt()
        for buffer, value in [(self.log, log), (self.lo, q[0]), (self.hi, q[1]), (self.mean, mean),
                              (self.std, torch.where(std > 1e-6, std, torch.ones_like(std)))]:
            buffer.copy_(value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        missing = torch.isnan(x)
        x = torch.where(self.log, torch.log1p(x.clamp(min=0)), x)
        z = (x.clamp(self.lo, self.hi) - self.mean) / self.std
        return torch.cat([z.masked_fill(missing, 0.0), missing.float()], dim=-1)


class CrossLayer(nn.Module):
    """DCN-v2 cross layer: x_{l+1} = x_0 * (W x_l + b) + x_l."""

    def __init__(self, d: int):
        super().__init__()
        self.linear = nn.Linear(d, d)

    def forward(self, x0: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return x0 * self.linear(x) + x


CATEGORY_DIM, EMBEDDING_DIM = 16, 32  # dcn: category embedding size; item/user embedding projection size


class HistoryAttention(nn.Module):
    """DIN-style target attention: each candidate weights its feed's history events by a small MLP over
    [event, candidate, event - candidate, event * candidate] and gets the weighted mean of the events.
    Events: item embedding + category, event type, source and position embeddings; the candidate query uses the
    same item projection and category table. Returns [feeds, candidates, EMBEDDING_DIM + 1]: the summary and a
    has-history flag (summary 0 for feeds without valid events)."""

    def __init__(self, config: NNModelConfig, history_length: int, hidden: int = 64):
        super().__init__()
        d = EMBEDDING_DIM
        self.scale = config.input_scale
        self.item = nn.Linear(128, d)
        self.category = nn.Embedding(N_CATEGORIES, d)
        self.event_type = nn.Embedding(N_TYPES, d)
        self.event_source = nn.Embedding(N_SOURCES, d)
        self.position = nn.Embedding(history_length, d)
        for table in (self.category, self.event_type, self.event_source, self.position):
            nn.init.normal_(table.weight, std=0.02)
        # Linear([e, q, e - q, e * q]) split into its parts, so the [F, C, H, .] tensor is built only once.
        self.from_event = nn.Linear(d, hidden)
        self.from_query = nn.Linear(d, hidden, bias=False)
        self.from_product = nn.Linear(d, hidden, bias=False)
        self.weight = nn.Linear(hidden, 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        positions = torch.arange(batch["history_type"].shape[1], device=batch["history_type"].device)
        events = (self.item(batch["history_embedding"].float() * self.scale) + self.category(batch["history_category"])
                  + self.event_type(batch["history_type"]) + self.event_source(batch["history_source"])
                  + self.position(positions)[None])  # [F, H, d]
        query = self.item(batch["embedding"].float() * self.scale) + self.category(batch["category"])  # [F, C, d]
        hidden = torch.relu(self.from_event(events)[:, None] + self.from_query(query)[:, :, None]
                            + self.from_product(events[:, None] * query[:, :, None]))  # [F, C, H, hidden]
        valid = batch["history_valid"][:, None, :]  # [F, 1, H]
        logits = self.weight(hidden).squeeze(-1).masked_fill(~valid, float("-inf"))
        has_history = valid.any(-1, keepdim=True)  # [F, 1, 1]
        weights = torch.where(has_history, torch.softmax(logits, dim=-1), torch.zeros_like(logits)).nan_to_num(0.0)
        summary = weights @ events  # [F, C, d]
        return torch.cat([summary, has_history.float().expand(-1, query.shape[1], -1)], dim=-1)


class DCN(nn.Module):
    """Stacked DCN-v2 scoring each candidate on its own (tabular features, category, optionally the item and
    user embeddings and an attention summary of the history); trained listwise like the transformer ranker."""

    def __init__(self, config: NNModelConfig, n_tabular: int, history_length: int = 0):
        super().__init__()
        self.config = config
        self.normalize = Normalizer(n_tabular)
        self.category = nn.Embedding(N_CATEGORIES, CATEGORY_DIM)
        d = 2 * n_tabular + CATEGORY_DIM
        if config.embedding_inputs:
            self.item = nn.Linear(128, EMBEDDING_DIM)
            self.user = nn.Linear(128, EMBEDDING_DIM)
            d += 2 * EMBEDDING_DIM
        if config.history_attention:
            self.history = HistoryAttention(config, history_length)
            d += EMBEDDING_DIM + 1
        self.cross = nn.ModuleList(CrossLayer(d) for _ in range(config.cross_layers))
        deep, width = [], d
        for _ in range(config.deep_layers):
            deep += [nn.Linear(width, config.width), nn.ReLU(), nn.Dropout(config.dropout)]
            width = config.width
        self.deep = nn.Sequential(*deep)
        self.score = nn.Linear(width, 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        inputs = [self.normalize(batch["tabular"]), self.category(batch["category"])]
        if self.config.embedding_inputs:
            scale = self.config.input_scale
            user = self.user(batch["user"].float() * scale)[:, None].expand(-1, batch["category"].shape[1], -1)
            inputs += [self.item(batch["embedding"].float() * scale), user]
        if self.config.history_attention:
            inputs.append(self.history(batch))
        x0 = x = torch.cat(inputs, dim=-1)
        for layer in self.cross:
            x = layer(x0, x)
        scores = self.score(self.deep(x)).squeeze(-1)
        return scores.masked_fill(~batch["valid"], float("-inf"))


def build_model(config: NNModelConfig, history_length: int, n_tabular: int) -> nn.Module:
    if config.kind == "transformer":
        return Ranker(config, history_length, n_tabular)
    if config.kind == "dcn":
        if not n_tabular:
            raise ValueError("The dcn model needs tabular features: set feature_groups in the config")
        return DCN(config, n_tabular, history_length)
    raise ValueError(f"Unknown model kind {config.kind!r}")


def listwise_loss(scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Softmax cross-entropy over each feed's candidates, averaged over the feed's positives, then feeds."""
    log_p = torch.log_softmax(scores, dim=1).masked_fill(target == 0, 0.0)
    positives = target.sum(dim=1)
    per_feed = -(log_p * target).sum(dim=1) / positives.clamp(min=1)
    return per_feed[positives > 0].mean()
