"""Appearance binding for the Edge-DINO model (model.explicit_geometry.binding).

The Edge model predicts structure (future edge features) and receives the current RGB frame as appearance. Routed
through a cross-attention memory, that appearance was not used (binding diagnostic of 2026-12-02: 1.3% of the
cross-attention weight on the RGB tokens, no preference for a token's own patch). This module replaces the memory
by three parts, one per cause:

1. Aligned fusion (route). The RGB patch feature of camera c, patch p is projected and added to the current-frame
   edge token of the same camera and patch, before the first block and again before every later block
   (`per_layer`), so the appearance of a contour travels with its token and reaches the deep layers although the
   prediction target (edges) does not contain it.
2. Alternating masking (learning dynamics, training only). Edges alone fit the training set, which starves a second
   input of gradient. Per sample, the current edge tokens are replaced by a learned mask token on a random subset of
   patches (`edge_partial`), on all patches (`edge_full`), or the RGB features are withheld (`rgb_drop`); the target
   stays the future edges of every patch. In masked positions structure has to be read from the RGB content.
   `split` is the symmetric mode: every patch keeps exactly one of the two streams (edges on a random share of the
   patches, RGB on the rest), so neither stream can be ignored. (First run, 2026-12-02: with edges masked in 40% of
   the samples and RGB withheld in 10%, the model used RGB and left the edge input almost unused; the edge map is
   computed from the RGB frame, so nothing but the training scheme makes it necessary.)
3. Appearance conservation (objective, training only). The RGB features of the future frame must be explained by
   moving the current ones: an attention map from the future tokens (queries) to the current tokens (keys) of the
   same camera transports the current RGB features, and the result is compared with the true future RGB features.
   Only the correspondence is predicted; appearance values are copied, never generated.

Nothing here adds tokens; inference runs part 1 only.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


class AppearanceBinding(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int, num_layers: int, config: dict):
        super().__init__()
        config = dict(config or {})
        unknown = set(config) - {"per_layer", "masking", "transport"}
        if unknown:
            raise ValueError(f"Unknown explicit_geometry.binding keys: {sorted(unknown)}")
        self.per_layer = bool(config.get("per_layer", True))
        self.num_layers = int(num_layers)
        self.inject = nn.ModuleList(
            nn.Linear(feature_dim, hidden_dim) for _ in range(self.num_layers if self.per_layer else 1))
        # Layer 0 enters on an equal footing with the edge patch embedding (default initialization); the
        # re-injections start small, so they keep appearance available without disturbing the residual stream.
        for projection in self.inject[1:]:
            nn.init.normal_(projection.weight, std=0.02)
            nn.init.zeros_(projection.bias)
        self.edge_mask_token = nn.Parameter(torch.randn(hidden_dim) * 0.02)

        masking = dict(config.get("masking") or {})
        unknown = set(masking) - {"edge_partial", "edge_full", "rgb_drop", "edge_ratio", "split", "split_ratio"}
        if unknown:
            raise ValueError(f"Unknown explicit_geometry.binding.masking keys: {sorted(unknown)}")
        self.p_edge_partial = float(masking.get("edge_partial", 0.3))
        self.p_edge_full = float(masking.get("edge_full", 0.1))
        self.p_rgb_drop = float(masking.get("rgb_drop", 0.1))
        self.p_split = float(masking.get("split", 0.0))
        low, high = masking.get("edge_ratio", (0.25, 0.75))
        self.edge_ratio = (float(low), float(high))
        low, high = masking.get("split_ratio", (0.25, 0.75))     # share of the patches that keep their edges
        self.split_ratio = (float(low), float(high))
        if min(self.p_edge_partial, self.p_edge_full, self.p_rgb_drop, self.p_split) < 0 or (
                self.p_edge_partial + self.p_edge_full + self.p_rgb_drop + self.p_split) > 1:
            raise ValueError("binding.masking probabilities must be non-negative and sum to at most 1.")
        for name, pair in (("edge_ratio", self.edge_ratio), ("split_ratio", self.split_ratio)):
            if not 0.0 <= pair[0] <= pair[1] <= 1.0:
                raise ValueError(f"binding.masking.{name} must be an increasing pair in [0, 1], got {pair}.")

        transport = dict(config.get("transport") or {})
        unknown = set(transport) - {"weight", "dim", "temperature"}
        if unknown:
            raise ValueError(f"Unknown explicit_geometry.binding.transport keys: {sorted(unknown)}")
        self.transport_weight = float(transport.get("weight", 0.1))
        if self.transport_weight < 0:
            raise ValueError("binding.transport.weight must be non-negative.")
        self.query = self.key = self.log_scale = None
        if self.transport_weight > 0:
            dim = int(transport.get("dim", 256))
            self.query = nn.Linear(hidden_dim, dim)
            self.key = nn.Linear(hidden_dim, dim)
            self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / float(transport.get("temperature", 0.07)))))

    # ------------------------------------------------------------------ part 2
    def sample_masks(self, batch_size: int, num_slots: int, patches: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """(edge_mask [B,S,P] bool: True = current edge token replaced by the mask token,
        rgb_keep [B,S,P] bool: True = the RGB feature of the patch is injected). One mode per sample."""
        u = torch.rand(batch_size, device=device)
        bounds = torch.tensor([self.p_edge_full, self.p_edge_partial, self.p_rgb_drop, self.p_split]).cumsum(0).tolist()
        full = u < bounds[0]
        partial = (u >= bounds[0]) & (u < bounds[1])
        dropped = (u >= bounds[1]) & (u < bounds[2])
        split = (u >= bounds[2]) & (u < bounds[3])
        low, high = self.edge_ratio
        ratio = low + (high - low) * torch.rand(batch_size, device=device)
        chosen = torch.rand(batch_size, num_slots, patches, device=device) < ratio[:, None, None]
        edge_mask = (partial[:, None, None] & chosen) | full[:, None, None].expand(-1, num_slots, patches)
        rgb_keep = (~dropped)[:, None, None].expand(-1, num_slots, patches)
        if self.p_split > 0:
            low, high = self.split_ratio
            share = low + (high - low) * torch.rand(batch_size, device=device)
            keeps_edge = torch.rand(batch_size, num_slots, patches, device=device) < share[:, None, None]
            in_split = split[:, None, None]
            edge_mask = edge_mask | (in_split & ~keeps_edge)        # these patches lose their edges and keep RGB
            rgb_keep = rgb_keep & ~(in_split & keeps_edge)          # the others keep their edges and lose RGB
        return edge_mask, rgb_keep

    def mask_edges(self, current_tokens: torch.Tensor, edge_mask: torch.Tensor) -> torch.Tensor:
        """current_tokens [B,N,D] (N = slots * patches, slot-major), edge_mask [B,S,P]."""
        token = self.edge_mask_token.to(current_tokens.dtype)
        return torch.where(edge_mask.flatten(1)[..., None], token, current_tokens)

    # ------------------------------------------------------------------ part 1
    def injections(self, rgb: torch.Tensor, rgb_keep=None) -> torch.Tensor:
        """rgb [B,S,P,C] -> [L,B,S*P,D]: what is added to the current-frame tokens before each block.

        Without per_layer only the first entry is non-zero.
        """
        x = rgb.to(self.inject[0].weight.dtype)
        first = self.inject[0](x)
        if self.per_layer:
            out = torch.stack([first] + [projection(x) for projection in self.inject[1:]])
        else:
            out = torch.cat((first[None], first.new_zeros((self.num_layers - 1, *first.shape))))
        if rgb_keep is not None:                                # [B] (whole sample) or [B,S,P] (per patch)
            keep = rgb_keep.view(1, -1, 1, 1, 1) if rgb_keep.ndim == 1 else rgb_keep[None, ..., None]
            out = out * keep.to(out.dtype)
        return out.flatten(2, 3)

    # ------------------------------------------------------------------ part 3
    def transport(self, hidden_current: torch.Tensor, hidden_future: torch.Tensor) -> torch.Tensor:
        """Attention of every future token over the current tokens of its camera: [B,S,P,P] (rows sum to 1)."""
        dtype = self.query.weight.dtype      # float32 in training (as before); the runtime's dtype at inference
        q = F.normalize(self.query(hidden_future.to(dtype)), dim=-1)
        k = F.normalize(self.key(hidden_current.to(dtype)), dim=-1)
        scale = self.log_scale.exp().clamp(max=100.0)
        return (scale * q @ k.transpose(-1, -2)).softmax(dim=-1)

    def transport_loss(self, hidden_current, hidden_future, rgb_current, rgb_future, slot_present, sigma):
        """Appearance-conservation loss and its metrics.

        hidden_*: final video-expert states [B,S,P,D] of the current / future tokens; rgb_*: DINOv3 RGB features
        [B,S,P,C] of the current frame (the values that are moved) and of the future frame (the target);
        slot_present [B,S]; sigma [B]: noise share of the future tokens (1 = pure noise). A sample counts with
        weight 1 - sigma: at high noise the future tokens say little about where things will be.
        Per patch the error is 1 - cosine. Half of the weight is spread evenly over the patches and half in
        proportion to how much the RGB feature of the patch changes, so the few patches where something moves are
        not drowned by the static ones (which a copy in place already explains).
        """
        attention = self.transport(hidden_current, hidden_future)
        current, target = rgb_current.float(), rgb_future.float()
        moved = attention @ current
        error = 1.0 - F.cosine_similarity(moved, target, dim=-1)                       # [B,S,P]
        change = (1.0 - F.cosine_similarity(current, target, dim=-1)).clamp(min=0.0)    # error of copying in place
        patches = error.shape[-1]
        weight = 0.5 / patches + 0.5 * change / change.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        valid = slot_present.to(device=error.device, dtype=error.dtype)
        per_sample = ((error * weight).sum(-1) * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        in_place = (((change * weight).sum(-1)) * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        sample_weight = (1.0 - sigma.to(device=error.device, dtype=error.dtype)).clamp(min=0.0)
        norm = sample_weight.sum().clamp(min=1e-6)
        loss = (per_sample * sample_weight).sum() / norm
        with torch.no_grad():
            metrics = {
                "transport_in_place": float(((in_place * sample_weight).sum() / norm).item()),
                # share of the attention that stays on the token's own patch (1 = pure copy in place)
                "transport_diagonal": float(attention.diagonal(dim1=-2, dim2=-1).mean().item()),
            }
        return loss, metrics
