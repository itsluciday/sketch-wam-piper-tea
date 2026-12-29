"""Content memory for the Edge-DINO model (model.explicit_geometry.memory).

Edge-WAM keeps what does not change and predicts what changes: the only input stream and the only prediction target
are the edges (structure); RGB (content) is a condition. Two earlier ways to give that condition failed in opposite
directions (data/binding_diag_20261202): as a cross-attention context the RGB tokens were ignored (1.3% of the
attention), and added to the current edge tokens (models/binding.py) the current RGB made the edge input redundant,
because the edges are computed from that very frame.

Here the RGB of the CURRENT frame never enters the network. The content comes from an earlier frame of the episode:

1. Memory tokens. The DINOv3 RGB features of the memory frame (head camera, 196 patches) are embedded and appended
   to the video tokens as one more clean frame. They attend only to each other, so they do not depend on the
   current observation. The current edge tokens attend to [current edges, memory]; future tokens and action tokens
   attend to everything. The tokens share the rotary positions of the head camera (same patch grid) at their own
   time index, so "the same place" and "a shifted place" are relative offsets, as between frames.
2. Recall (training only). From the final state of every current head-camera edge token an attention map over the
   memory tokens reads the memory's RGB features; the result is compared with the true RGB features of the current
   frame, which serve as the target only. Only the place to read from is predicted; the content is copied.
3. Carry (training only). The same read from the future tokens, compared with the true RGB features of the future
   frame: the content has to follow the predicted structure.

In-trunk read (MiniWAM_memread, `read: {layer: L}` and `edge: true`; user, 2026-12-13). Evaluations showed that the
model above uses its memory at the first policy call only, when the memory frame is the current frame and every edge
token finds its content at its own position; later the read of parts 2 and 3 is a side branch whose result never
returns to the network. Two changes make the memory usable at every step:

4. `edge: true`. A memory token also embeds the EDGE features of the memory frame, so a current edge token can find
   its place in the memory by comparing structure with structure; the RGB features are what is then read there.
5. `read: {layer: L}`. The read of part 2 happens inside the network: after block L every current head-camera token
   reads the memory's RGB features with its attention map and adds them (embedded, zero at initialisation) to
   itself, so the remaining blocks, the future tokens and the action tokens see the content at the place where it
   is now. The recall loss supervises this very attention map (the current RGB frame stays a target only). The carry
   loss is unchanged (final states) and gets its own key projection.

Which earlier frame: training draws it at random (first frame of the episode with probability `first_prob`, else a
frame `min_age` or more steps back with a log-uniform age), so one checkpoint can be run with a memory written once
at the start or refreshed during the episode. Offline check of 2026-12-02 (data/binding_diag_20261202/
memory_probe.py, small probe on DINO features): edges locate their content when the memory is recent (colour of
relocated blocks 91% with a memory 16 steps old), not when it is the first frame (53%, chance about 40%).
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


def memory_frame(frame_idx: int, first_prob: float, min_age: int, u_first: float, u_age: float) -> int:
    """Index of the memory frame for a sample at `frame_idx` (u_first, u_age: uniform numbers in [0, 1)).

    The first `min_age` frames of an episode and a share `first_prob` of the others use frame 0; the rest use a
    frame whose age is log-uniform between `min_age` and `frame_idx`.
    """
    if frame_idx <= min_age or u_first < first_prob:
        return 0
    age = int(round(min_age * math.exp(u_age * math.log(frame_idx / min_age))))
    return frame_idx - min(max(age, min_age), frame_idx)


class ContentMemory(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int, config: dict):
        super().__init__()
        config = dict(config or {})
        unknown = set(config) - {"first_prob", "min_age", "time_index", "recall", "carry", "edge", "read"}
        if unknown:
            raise ValueError(f"Unknown explicit_geometry.memory keys: {sorted(unknown)}")
        self.first_prob = float(config.get("first_prob", 0.25))
        self.min_age = int(config.get("min_age", 16))
        self.time_index = int(config.get("time_index", 2))      # current frame 0, future frame 1
        if not 0.0 <= self.first_prob <= 1.0 or self.min_age < 1 or self.time_index < 2:
            raise ValueError("memory: first_prob must be in [0, 1], min_age >= 1 and time_index >= 2.")
        recall, carry = dict(config.get("recall") or {}), dict(config.get("carry") or {})
        unknown = (set(recall) - {"weight", "dim", "temperature"}) | (set(carry) - {"weight"})
        if unknown:
            raise ValueError(f"Unknown explicit_geometry.memory.recall / carry keys: {sorted(unknown)}")
        self.recall_weight = float(recall.get("weight", 0.1))
        self.carry_weight = float(carry.get("weight", 0.1))
        if min(self.recall_weight, self.carry_weight) < 0:
            raise ValueError("memory.recall.weight and memory.carry.weight must be non-negative.")

        self.edge = bool(config.get("edge", False))
        read = config.get("read")
        if read is not None and set(read) != {"layer"}:
            raise ValueError(f"explicit_geometry.memory.read takes exactly the key 'layer', got {sorted(read)}.")
        self.read_layer = None if read is None else int(read["layer"])     # read after this many blocks
        if self.read_layer is not None and (self.read_layer < 1 or self.recall_weight <= 0):
            raise ValueError("memory.read needs layer >= 1 and memory.recall.weight > 0 (the recall loss supervises "
                             "where the read points).")

        self.embed = nn.Linear(feature_dim, hidden_dim)
        self.embed_edge = None
        if self.edge:
            # Own random stream (CALVIN pair with / without memory.edge, 2026-12-21): every other parameter of the
            # model gets the same initialisation in both arms.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(torch.initial_seed() + 104729)
                self.embed_edge = nn.Linear(feature_dim, hidden_dim, bias=False)
        self.type_embedding = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        dim = int(recall.get("dim", 256))
        # Only the parts a loss reaches exist, so that every parameter receives a gradient in training.
        self.query_current = nn.Linear(hidden_dim, dim) if self.recall_weight > 0 else None
        self.query_future = nn.Linear(hidden_dim, dim) if self.carry_weight > 0 else None
        self.key = self.log_scale = None
        if self.recall_weight > 0 or self.carry_weight > 0:
            self.key = nn.Linear(hidden_dim, dim)
            self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / float(recall.get("temperature", 0.07)))))
        self.read_embed = self.key_future = None
        if self.read_layer is not None:
            self.read_embed = nn.Linear(feature_dim, hidden_dim, bias=False)
            nn.init.zeros_(self.read_embed.weight)              # the network starts as the model without the read
            if self.carry_weight > 0:                           # the carry read uses final states, the recall read
                self.key_future = nn.Linear(hidden_dim, dim)    # the states after block `layer`: separate keys

    def tokens(self, rgb: torch.Tensor, dtype: torch.dtype, edge: torch.Tensor = None) -> torch.Tensor:
        """RGB features of the memory frame [B,P,C] (with `edge: true` also its edge features) -> memory tokens
        [B,P,D]."""
        weight = self.embed.weight
        tokens = self.embed(rgb.to(weight.dtype)) + self.type_embedding
        if self.embed_edge is not None:
            if edge is None or edge.shape != rgb.shape:
                raise ValueError("memory.edge needs the edge features of the memory frame, shaped as its RGB features.")
            tokens = tokens + self.embed_edge(edge.to(weight.dtype))
        return tokens.to(dtype)

    def read(self, hidden_query: torch.Tensor, hidden_memory: torch.Tensor, future: bool = False) -> torch.Tensor:
        """Attention of every query token over the memory tokens: [B,P,P], rows sum to 1."""
        projection = self.query_future if future else self.query_current
        if projection is None:
            raise ValueError("This read has no trained projection (memory.recall / memory.carry weight is 0).")
        dtype = projection.weight.dtype                         # float32 in training; the runtime's dtype at inference
        key = self.key_future if future and self.key_future is not None else self.key
        q = F.normalize(projection(hidden_query.to(dtype)), dim=-1)
        k = F.normalize(key(hidden_memory.to(dtype)), dim=-1)
        return (self.log_scale.exp().clamp(max=100.0) * q @ k.transpose(-1, -2)).softmax(dim=-1)

    def trunk_read(self, hidden_query, hidden_memory, memory_rgb, present):
        """In-trunk read (memory.read). hidden_query / hidden_memory [B,P,D]: states after block `read_layer` of the
        head camera's current tokens and of the memory tokens; memory_rgb [B,P,C]; present [B] bool.
        Returns the attention [B,P,P] (supervised by the recall loss) and the update [B,P,D] to add to the query
        tokens: the memory's RGB features read with that attention, embedded; zero for samples without a memory."""
        attention = self.read(hidden_query, hidden_memory)
        weight = self.read_embed.weight
        content = attention.to(weight.dtype) @ memory_rgb.to(weight.dtype)
        update = self.read_embed(content) * present.to(device=content.device, dtype=content.dtype)[:, None, None]
        return attention, update

    @staticmethod
    def read_loss(attention, memory_rgb, target_rgb, sample_weight, patch_valid=None):
        """Error of the content read from the memory, and of reading it in place (no attention).

        attention [B,P,P]; memory_rgb, target_rgb [B,P,C]; sample_weight [B]. Per patch the error is 1 - cosine.
        Half of the weight is spread evenly over the patches and half in proportion to the error of the in-place
        read, so the few patches whose content has moved since the memory frame are not drowned by the static ones.
        patch_valid [B,P] bool (optional): query patches that count (action_attention pruning drops the others
        from the network; their states are zeros). All True gives exactly the weights without it.
        """
        memory, target = memory_rgb.float(), target_rgb.float()
        error = 1.0 - F.cosine_similarity(attention.float() @ memory, target, dim=-1)          # [B,P]
        change = (1.0 - F.cosine_similarity(memory, target, dim=-1)).clamp(min=0.0)
        if patch_valid is None:
            weight = 0.5 / error.shape[-1] + 0.5 * change / change.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        else:
            valid = patch_valid.to(device=error.device, dtype=error.dtype)
            change = change * valid
            weight = valid * 0.5 / valid.sum(dim=-1, keepdim=True).clamp(min=1.0) \
                + 0.5 * change / change.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        sample_weight = sample_weight.to(device=error.device, dtype=error.dtype)
        norm = sample_weight.sum().clamp(min=1e-6)
        loss = ((error * weight).sum(-1) * sample_weight).sum() / norm
        in_place = ((change * weight).sum(-1) * sample_weight).sum() / norm
        return loss, in_place.detach()

    def losses(self, hidden_current, hidden_future, hidden_memory, memory_rgb, rgb_current, rgb_future,
               present, sigma, recall_attention=None, patch_valid=None, carry_valid=None):
        """Recall and carry losses with their metrics.

        hidden_*: final video-expert states [B,P,D] of the head camera's current tokens, its future tokens and the
        memory tokens. memory_rgb / rgb_current / rgb_future [B,P,C]: DINOv3 RGB features of the memory frame (the
        values that are read) and of the current / future frame (targets). present [B] bool: samples whose head
        camera and memory exist. sigma [B]: noise share of the future tokens; a sample counts in the carry loss
        with weight 1 - sigma, because at high noise the future tokens say little about where things will be.
        recall_attention [B,P,P]: with memory.read, the attention of the in-trunk read (trunk_read); the recall loss
        is then computed on it and hidden_current is not used.
        patch_valid [B,P] bool (optional): head-camera patches that kept their own tokens (see read_loss).
        carry_valid [B,P] bool (optional): the same for the future tokens when they differ from the current ones
        (MiniWAM_sparse, token_keep.score=structure: the instantiated future positions); default patch_valid.
        """
        if (recall_attention is None) != (self.read_layer is None):
            raise ValueError("The recall loss needs the attention of the in-trunk read exactly when memory.read is set.")
        valid = present.to(device=hidden_current.device, dtype=torch.float32)
        total = hidden_current.new_zeros((), dtype=torch.float32)
        metrics = {}
        if self.recall_weight > 0:
            attention = self.read(hidden_current, hidden_memory) if recall_attention is None else recall_attention
            loss, in_place = self.read_loss(attention, memory_rgb, rgb_current, valid, patch_valid)
            total = total + self.recall_weight * loss
            metrics.update(loss_recall=float(loss.detach().item()), recall_in_place=float(in_place.item()),
                           recall_diagonal=float(attention.detach().diagonal(dim1=-2, dim2=-1).mean().item()))
        if self.carry_weight > 0:
            attention = self.read(hidden_future, hidden_memory, future=True)
            weight = valid * (1.0 - sigma.to(device=valid.device, dtype=valid.dtype)).clamp(min=0.0)
            loss, in_place = self.read_loss(attention, memory_rgb, rgb_future, weight,
                                            patch_valid if carry_valid is None else carry_valid)
            total = total + self.carry_weight * loss
            metrics.update(loss_carry=float(loss.detach().item()), carry_in_place=float(in_place.item()))
        return total, metrics
