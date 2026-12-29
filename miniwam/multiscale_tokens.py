"""Multi-scale video tokens for the native-feature (Wan-VAE) MiniWAM.

Per camera slot and frame, the full 2x2-patch grid (Gh x Gw tokens, 14 x 14 for 224 px) is
replaced by
  * 1 global token  : mean of the frame's patch tokens + a learned scale vector (no prediction);
  * R regular tokens: one per 2x2 group of patches (a "cell", 7 x 7 = 49), embedded by a new
                      stride-4 convolution that starts as the average of the four patch
                      embeddings; each predicts its whole 4x4-latent block of the future frame;
  * 4K detail tokens: the original patch tokens of K selected cells; each predicts a residual
                      added to its cell's regular prediction.
The future prediction is rebuilt at full latent resolution, so every position is supervised
(unlike token_keep, which drops positions from the loss).

Cells: in training each sample gets K drawn from `train_cells` (padded to the largest choice and
masked, so sequence length is fixed), chosen without replacement from an equal mixture of a
uniform distribution and the cells' occupancy (distance of the clean current latent from a blank
edge latent). At inference K = `eval_cells`, chosen by `eval_rule` (occupancy | change | random |
none). The same cells are used for the current and every future frame of a slot.

Rule `change`: cells are ranked by how much the Edge map of the cell is about to change. In
training the ranking is the cached label (per-cell |edge(t+h) - edge(t)|, see
cluster/cache_cell_change.py); a small scorer on the clean current latent is trained to predict
that label and supplies the ranking at inference. `eval_cells` and `eval_rule` may be given per
camera role as [main, wrist] (e.g. change for the main camera, occupancy for the wrist camera,
whose whole image moves); slots with fewer cells are padded and masked.

RoPE: all scales share the patch coordinate system; regular tokens sit at cell centres
(half-integer positions) and the global token at the frame centre. Frequencies at real-valued
positions are computed from the same per-axis angles as VideoDiT's integer tables.
"""
from __future__ import annotations

import math
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .models.video_dit import VideoHead

EVAL_RULES = ("occupancy", "change", "random", "none")


def _pair(value, cast):
    """One value for both camera roles, or [main, wrist]."""
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"expected one value or [main, wrist], got {value}")
        return (cast(value[0]), cast(value[1]))
    return (cast(value), cast(value))


class ChangeScorer(nn.Module):
    """Clean current latent [N,C,H,W] -> one logit per 4x4-latent cell [N,(H/4)*(W/4)]."""

    def __init__(self, in_channels: int, cells: int, dim: int = 192, layers: int = 2, heads: int = 4):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_channels, dim // 2, 3, 2, 1), nn.GELU(), nn.Conv2d(dim // 2, dim, 3, 2, 1))
        self.pos = nn.Parameter(torch.zeros(cells, dim))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, 1)

    def forward(self, current: torch.Tensor) -> torch.Tensor:
        x = self.stem(current).flatten(2).transpose(1, 2)
        return self.out(self.norm(self.body(x + self.pos))).squeeze(-1)


class MultiScaleTokens(nn.Module):
    def __init__(self, video_dit, train_cells, eval_cells, eval_rule="occupancy",
                 uniform_fraction: float = 0.5, grid_cells: int = 49, score_loss_weight: float = 1.0):
        super().__init__()
        if tuple(video_dit.patch_size) != (1, 2, 2):
            raise ValueError(f"multiscale tokens need VideoDiT patch size (1,2,2), got {video_dit.patch_size}")
        if video_dit.frame0_projection is not None:
            raise ValueError("multiscale tokens need patched current frames (no frame0_projection)")
        self.train_cells = tuple(int(k) for k in train_cells)
        if not self.train_cells or min(self.train_cells) < 0:
            raise ValueError(f"train_cells must be non-negative integers, got {train_cells}")
        self.eval_cells = _pair(eval_cells, int)
        self.eval_rule = _pair(eval_rule, str)
        if any(rule not in EVAL_RULES for rule in self.eval_rule):
            raise ValueError(f"eval_rule must be one of {EVAL_RULES}, got {eval_rule!r}")
        self.score_loss_weight = float(score_loss_weight)
        if not 0.0 <= uniform_fraction <= 1.0:
            raise ValueError(f"uniform_fraction must be in [0,1], got {uniform_fraction}")
        self.uniform_fraction = float(uniform_fraction)

        patch = video_dit.patch_embedding
        hidden = patch.out_channels
        self.regular_embedding = nn.Conv3d(patch.in_channels, hidden, (1, 4, 4), stride=(1, 4, 4))
        with torch.no_grad():
            # Starts as the mean of the four 2x2 patch embeddings it covers.
            self.regular_embedding.weight.copy_(patch.weight.repeat(1, 1, 1, 2, 2) / 4)
            self.regular_embedding.bias.copy_(patch.bias)
        self.regular_head = VideoHead(hidden, video_dit.out_channels, (1, 4, 4), video_dit.head.norm.eps)
        self.scale_embedding = nn.Parameter(torch.zeros(3, hidden))  # global, regular, detail
        self.change_scorer = ChangeScorer(patch.in_channels, int(grid_cells)) if "change" in self.eval_rule else None
        self.out_channels = int(video_dit.out_channels)
        # Per-axis RoPE angles, recovered from VideoDiT's tables (table[p] = exp(i p theta)).
        for name, table in zip(("t", "h", "w"), video_dit.freqs):
            self.register_buffer(f"rope_theta_{name}", torch.angle(table[1]).double(), persistent=False)

    # ── cell selection ─────────────────────────────────────────────────────────────────────
    @staticmethod
    def cell_scores(current: torch.Tensor, blank: torch.Tensor) -> torch.Tensor:
        """[B,S,C,H,W] clean current latents -> [B,S,(H/4)*(W/4)] occupancy per 4x4 cell."""
        b, s, _, h, w = current.shape
        distance = (current.float() - blank.to(current.device, torch.float32)[None, None]).norm(dim=2)
        return F.avg_pool2d(distance.reshape(b * s, 1, h, w), 4).reshape(b, s, -1)

    def eval_settings(self) -> tuple[tuple[int, int], tuple[str, str]]:
        """(cells, rule) per camera role (main, wrist), overridable per process for inference sweeps.

        MINIWAM_MULTISCALE_CELLS / MINIWAM_MULTISCALE_RULE take one value or "main,wrist".
        """
        cells, rule = self.eval_cells, self.eval_rule
        if "MINIWAM_MULTISCALE_CELLS" in os.environ:
            cells = _pair(os.environ["MINIWAM_MULTISCALE_CELLS"].split(",") if "," in os.environ["MINIWAM_MULTISCALE_CELLS"]
                          else os.environ["MINIWAM_MULTISCALE_CELLS"], int)
        if "MINIWAM_MULTISCALE_RULE" in os.environ:
            value = os.environ["MINIWAM_MULTISCALE_RULE"]
            rule = _pair(value.split(",") if "," in value else value, str)
        for item in rule:
            if item not in EVAL_RULES:
                raise ValueError(f"MINIWAM_MULTISCALE_RULE must be one of {EVAL_RULES}, got {item!r}")
            if item == "change" and self.change_scorer is None:
                raise ValueError("MINIWAM_MULTISCALE_RULE=change needs a checkpoint trained with the change rule.")
        return cells, rule

    def predict_change(self, current: torch.Tensor) -> torch.Tensor:
        """[B,S,C,H,W] clean current latents -> [B,S,cells] change logits."""
        b, s = current.shape[:2]
        weight = self.change_scorer.out.weight
        return self.change_scorer(current.reshape(b * s, *current.shape[2:]).to(weight.dtype)).reshape(b, s, -1).float()

    def ranking(self, occupancy: torch.Tensor, change: Optional[torch.Tensor], roles, rules) -> torch.Tensor:
        """Per-slot ranking scores [B,S,cells]: `change` where the slot's rule asks for it, else occupancy.

        Both are normalised to sum to one per slot, so the training mixture treats them alike.
        """
        def norm(x):
            x = x.float().clamp(min=0) + 1e-6
            return x / x.sum(-1, keepdim=True)
        scores = norm(occupancy)
        use = torch.tensor([rules[role] == "change" for role in roles], device=occupancy.device)
        if use.any():
            if change is None:
                raise ValueError("the change rule needs per-cell change scores (label in training, scorer at inference).")
            scores = torch.where(use[None, :, None], norm(change), scores)
        return scores

    def select(self, scores: torch.Tensor, training: bool, generator: Optional[torch.Generator] = None,
               roles=None):
        """Return cells [B,S,K] (long) and valid [B,S,K] (bool). `roles[s]` is 0 (main) or 1 (wrist)."""
        b, s, n = scores.shape
        device = scores.device
        if training:
            k = min(max(self.train_cells), n)
            choices = torch.tensor(self.train_cells, device=device).clamp(max=n)
            per_sample = choices[torch.randint(len(self.train_cells), (b,), device=device)]
            occupancy = scores.clamp(min=0) + 1e-6
            mix = self.uniform_fraction / n + (1 - self.uniform_fraction) * occupancy / occupancy.sum(-1, keepdim=True)
            gumbel = -torch.log(-torch.log(torch.rand(b, s, n, device=device).clamp(1e-12, 1 - 1e-7)))
            cells = (mix.log() + gumbel).topk(k, dim=-1).indices if k else scores.new_zeros(b, s, 0, dtype=torch.long)
            valid = (torch.arange(k, device=device)[None, None, :] < per_sample[:, None, None]).expand(b, s, k)
            return cells, valid
        cells_by_role, rule_by_role = self.eval_settings()
        roles = [0] * s if roles is None else list(roles)
        per_slot = [0 if rule_by_role[role] == "none" else min(max(cells_by_role[role], 0), n) for role in roles]
        k = max(per_slot) if per_slot else 0
        if k == 0:
            return scores.new_zeros(b, s, 0, dtype=torch.long), torch.zeros(b, s, 0, dtype=torch.bool, device=device)
        keys = scores
        random_slots = torch.tensor([rule_by_role[role] == "random" for role in roles], device=device)
        if random_slots.any():
            noise = torch.rand(b, s, n, generator=generator, device="cpu").to(device)
            keys = torch.where(random_slots[None, :, None], noise.to(scores.dtype), scores)
        cells = keys.topk(k, dim=-1).indices
        valid = torch.arange(k, device=device)[None, None, :] < torch.tensor(per_slot, device=device)[None, :, None]
        return cells, valid.expand(b, s, k)

    # ── RoPE at real-valued positions ──────────────────────────────────────────────────────
    def rope(self, t: torch.Tensor, h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        parts = []
        for pos, theta in ((t, self.rope_theta_t), (h, self.rope_theta_h), (w, self.rope_theta_w)):
            angle = pos.double()[..., None] * theta
            parts.append(torch.polar(torch.ones_like(angle), angle))
        return torch.cat(parts, dim=-1).to(torch.complex64)

    # ── token construction / reconstruction ────────────────────────────────────────────────
    def build(self, pre: dict, video: torch.Tensor, cells: torch.Tensor, valid: torch.Tensor,
              slot_present: torch.Tensor, rope_stride: int) -> dict:
        """Replace `pre`'s full-grid video tokens by multi-scale tokens (same dict contract)."""
        b, s = video.shape[:2]
        meta = pre["flat"]["meta"]
        frames, gh, gw = meta["grid_size"]
        if gh % 2 or gw % 2:
            raise ValueError(f"multiscale tokens need an even patch grid, got {gh}x{gw}")
        if int(meta["num_current_tokens"]) != gh * gw:
            raise ValueError("multiscale tokens need a clean, patched current frame")
        p, ch, cw = gh * gw, gh // 2, gw // 2
        r, k = ch * cw, cells.shape[-1]
        f = 1 + r + 4 * k
        d = pre["tokens"].shape[-1]
        device = video.device
        se = self.scale_embedding.to(pre["tokens"].dtype)

        tok = pre["tokens"].reshape(b, s, frames, p, d)
        glob = tok.mean(dim=3, keepdim=True) + se[0]
        reg = self.regular_embedding(video.reshape(b * s, *video.shape[2:]).to(self.regular_embedding.weight.dtype))
        reg = rearrange(reg, "(b s) d t h w -> b s t (h w) d", b=b, s=s).to(tok.dtype) + se[1]
        ci, cj = cells // cw, cells % cw
        offsets = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], device=device)
        ph = (2 * ci[..., None] + offsets[:, 0]).reshape(b, s, 4 * k)
        pw = (2 * cj[..., None] + offsets[:, 1]).reshape(b, s, 4 * k)
        patch_idx = ph * gw + pw                                                    # [B,S,4K]
        det = torch.gather(tok, 3, patch_idx[:, :, None, :, None].expand(-1, -1, frames, -1, d)) + se[2]
        tokens = torch.cat((glob, reg, det), dim=3).reshape(b, s * frames * f, d)

        def per_frame(x):  # [B, S*T*P, ...] -> first token of each frame, repeated F times
            x = x.reshape(b, s, frames, p, *x.shape[2:])[:, :, :, :1]
            return x.expand(-1, -1, -1, f, *x.shape[4:])

        t_mod = per_frame(pre["t_mod"]).reshape(b, s * frames * f, *pre["t_mod"].shape[2:])
        context_mask = per_frame(pre["context_mask"]).reshape(b, s * frames * f, -1)
        t_head = per_frame(pre["flat"]["t"].reshape(b, s * frames * p, -1))       # [B,S,T,F,D]

        # positions [B,S,T,F]
        offset = torch.tensor(pre["slot_ids"], device=device, dtype=torch.float64)[:, None] * rope_stride
        cell_h = (2 * torch.arange(ch, device=device, dtype=torch.float64) + 0.5).repeat_interleave(cw)
        cell_w = (2 * torch.arange(cw, device=device, dtype=torch.float64) + 0.5).repeat(ch)
        h = torch.cat((torch.full((b, s, 1), (gh - 1) / 2, device=device, dtype=torch.float64),
                       cell_h.expand(b, s, r), ph.double()), dim=2)
        w = torch.cat((torch.full((b, s, 1), (gw - 1) / 2, device=device, dtype=torch.float64),
                       cell_w.expand(b, s, r), pw.double()), dim=2) + offset[None]
        t = torch.arange(frames, device=device, dtype=torch.float64)[None, None, :, None].expand(b, s, frames, f)
        h = h[:, :, None].expand(b, s, frames, f)
        w = w[:, :, None].expand(b, s, frames, f)
        freqs = self.rope(t, h, w).reshape(b, s * frames * f, 1, -1)

        present = torch.cat((torch.ones(b, s, 1 + r, dtype=torch.bool, device=device),
                             valid.repeat_interleave(4, dim=2)), dim=2)
        present = (present[:, :, None] & slot_present[:, :, None, None]).expand(b, s, frames, f)

        selected = dict(pre)
        selected.update(tokens=tokens, t_mod=t_mod, context_mask=context_mask, freqs=freqs,
                        tokens_per_slot=frames * f, tokens_per_frame=f, current_tokens_per_slot=f,
                        token_present=present.reshape(b, s * frames * f))
        selected["multiscale"] = dict(t_head=t_head, patch_idx=patch_idx, valid=valid, frames=frames,
                                      grid=(gh, gw), regular=r, cells=k, per_frame=f, batch=b, slots=s)
        return selected

    def reconstruct(self, out_tokens: torch.Tensor, video_head: nn.Module, state: dict) -> torch.Tensor:
        """Multi-scale output tokens -> [B,S,C,T,H,W] prediction (current frame = zeros)."""
        b, s, frames, f = state["batch"], state["slots"], state["frames"], state["per_frame"]
        gh, gw = state["grid"]
        r, k, c = state["regular"], state["cells"], self.out_channels
        x = out_tokens.reshape(b, s, frames, f, -1)[:, :, 1:]
        th = state["t_head"][:, :, 1:]
        n = b * s * (frames - 1)
        reg = self.regular_head(x[:, :, :, 1:1 + r].reshape(n, r, -1), th[:, :, :, 1:1 + r].reshape(n, r, -1))
        pred = rearrange(reg, "n (h w) (ph pw c) -> n c (h ph) (w pw)", h=gh // 2, w=gw // 2, ph=4, pw=4, c=c)
        if k:
            det = video_head(x[:, :, :, 1 + r:].reshape(n, 4 * k, -1), th[:, :, :, 1 + r:].reshape(n, 4 * k, -1))
            weight = state["valid"].repeat_interleave(4, dim=2)[:, :, None].expand(-1, -1, frames - 1, -1)
            det = det * weight.reshape(n, 4 * k, 1).to(det.dtype)
            index = state["patch_idx"][:, :, None].expand(-1, -1, frames - 1, -1).reshape(n, 4 * k, 1)
            grid = det.new_zeros(n, gh * gw, det.shape[-1]).scatter_add(1, index.expand(-1, -1, det.shape[-1]), det)
            pred = pred + rearrange(grid, "n (h w) (ph pw c) -> n c (h ph) (w pw)", h=gh, w=gw, ph=2, pw=2, c=c)
        pred = pred.reshape(b, s, frames - 1, c, *pred.shape[-2:]).permute(0, 1, 3, 2, 4, 5)
        return torch.cat((torch.zeros_like(pred[:, :, :, :1]), pred), dim=3)
