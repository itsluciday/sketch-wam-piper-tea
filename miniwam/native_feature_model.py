"""Multiview direct native-feature MiniWAM ablation.

This ablation predicts either Wan-VAE or DINOv3 future features directly
instead of predicting the compact E_phi latent. It uses one shared VideoDiT
for all camera slots and the same multiview slot/present contract as MiniWAM.
"""

from __future__ import annotations

import math
import os
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models.action_dit import ActionDiT
from .models.context_encoder import ContextEncoder
from .models.binding import AppearanceBinding
from .models.memory import ContentMemory
from .models.rgb_context import RGBContextTokens
from .models.mot import MoT
from .models.scheduler import FlowMatchScheduler
from .models.video_dit import VideoDiT


# token_keep scores that need no blank reference latent:
#   external - per-patch scores supplied with the batch (Edge occupancy of the edge map);
#   random   - a uniformly random subset per sample (fixed across the denoising steps of one call);
#   grid     - input independent: a checkerboard at ratio 0.5, one patch per 2x2 block at ratio 0.25.
#   tome     - ToMe-style merging instead of dropping: two rounds of bipartite soft matching on the clean
#              current features merge similar patches (same groups in the future frame); the transformer
#              sees one size-weighted mean token per group and its output is copied back to every member.
#   action_attention - FastV-style in-network pruning: the first `layer` MoT layers see every video token,
#              then the patches with the least attention from the action queries are dropped.
#   structure - structure-sparse tokens (MiniWAM_sparse, 2026-12-12), driven by the Edge occupancy of the current
#              frame (token_score_main/wrist, mean LDC edge probability per patch). One budget of
#              ratio x (camera tokens of the current and the future frame of every camera) per sample:
#              current frame - patches with occupancy < empty_threshold are dropped (their emptiness is coded by
#                         their absence); the others are single tokens up to current_share of the budget, beyond
#                         that they are ToMe-merged within their camera (outputs copied back to every member);
#              future frame - the rest of the budget, at the positions of the current structure (ranked by their
#                         occupancy) and then of a `ring`-patch ring around it (ranked by the neighbouring
#                         occupancy); positions that are not instantiated are taken as unchanged and do not enter
#                         the video loss.
#              The total is fixed per sample; the split between the two frames adapts to each scene.
REFERENCE_FREE_KEEP_SCORES = ("external", "random", "grid", "tome", "action_attention", "structure")
# Optional token_keep keys for the dropping scores (external, random, blank_distance):
#   allocation: joint - one top-K over the patches of all cameras (K = ratio x patches of one camera x
#              cameras), so a camera with more high-score patches gets more tokens; default per_camera.
#   prune_ratio      - drop to prune_ratio by the score first, then ToMe-merge the kept patches of each
#              camera down to `ratio` (outputs copied back to every kept patch; dropped ones unsupervised).
#   dense_ratio      - score-guided merging, nothing dropped: the dense_ratio x patches of each camera with the
#              highest score (Edge occupancy) stay single tokens, ToMe merges all other patches into the rest
#              of the `ratio` budget; outputs are copied back to every member, so all positions are supervised.
PER_PATCH_KEEP_SCORES = ("external", "random", "blank_distance")


def _load_token_keep(cfg):
    """Resolve token_keep config; the blank latent comes from a hashed file."""
    if not cfg:
        return None
    import hashlib
    keep = {"ratio": float(cfg["ratio"]), "score": cfg.get("score", "blank_distance")}
    if keep["score"] == "action_attention":
        keep["layer"] = int(cfg.get("layer", 2))
    if keep["score"] == "structure":
        keep["current_share"] = float(cfg.get("current_share", 0.5))
        keep["empty_threshold"] = float(cfg.get("empty_threshold", 0.003))
        keep["ring"] = int(cfg.get("ring", 1))
    if cfg.get("allocation", "per_camera") != "per_camera":
        keep["allocation"] = cfg["allocation"]
    if cfg.get("prune_ratio") is not None:
        keep["prune_ratio"] = float(cfg["prune_ratio"])
    if cfg.get("dense_ratio") is not None:
        keep["dense_ratio"] = float(cfg["dense_ratio"])
    path = cfg.get("blank_latent_path")
    if path is None:
        if keep["score"] not in REFERENCE_FREE_KEEP_SCORES:
            raise ValueError(f"token_keep needs blank_latent_path unless score is one of {REFERENCE_FREE_KEEP_SCORES}.")
        return keep
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if digest != cfg["blank_latent_sha256"]:
        raise ValueError(f"token_keep blank latent digest mismatch: {path}")
    keep["blank_latent"] = torch.load(path, map_location="cpu", weights_only=True)
    return keep


def _load_multiscale(cfg):
    """Resolve the multiscale-token config; the blank latent comes from a hashed file."""
    if not cfg:
        return None
    import hashlib
    path = cfg["blank_latent_path"]
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if digest != cfg["blank_latent_sha256"]:
        raise ValueError(f"multiscale blank latent digest mismatch: {path}")
    return {"train_cells": list(cfg.get("train_cells", [0, 2, 4, 6, 8, 12])),
            "eval_cells": cfg.get("eval_cells", 6),
            "eval_rule": cfg.get("eval_rule", "occupancy"),
            "uniform_fraction": float(cfg.get("uniform_fraction", 0.5)),
            "score_loss_weight": float(cfg.get("score_loss_weight", 1.0)),
            "blank_latent": torch.load(path, map_location="cpu", weights_only=True)}


class MiniWAMNativeFeatureModel(nn.Module):
    """Direct native-feature ablation with a shared multiview video expert.

    """

    def __init__(
        self,
        video_dit: VideoDiT,
        action_dit: ActionDiT,
        context_encoder: ContextEncoder,
        mot: MoT,
        video_scheduler: FlowMatchScheduler,
        action_scheduler: FlowMatchScheduler,
        independent_timesteps: bool = True,
        lambda_video: float = 1.0,
        lambda_action: float = 1.0,
        default_num_future_frames: Optional[int] = None,
        max_main_slots: int = 2,
        max_wrist_slots: int = 1,
        camera_rope_slot_stride: int = 32,
        visual_encoder_type: str = "wan_vae",
        visual_encoder_metadata: Optional[dict] = None,
        current_rgb_conditioning: str = "self_attention",
        explicit_geometry: Optional[dict] = None,
        token_keep: Optional[dict] = None,
        multiscale: Optional[dict] = None,
    ):
        super().__init__()
        if int(max_main_slots) < 1:
            raise ValueError(f"max_main_slots must be positive, got {max_main_slots}.")
        if int(max_wrist_slots) < 0:
            raise ValueError(f"max_wrist_slots must be non-negative, got {max_wrist_slots}.")
        if int(camera_rope_slot_stride) < 1:
            raise ValueError(
                f"camera_rope_slot_stride must be positive, got {camera_rope_slot_stride}."
            )
        self.video_dit = video_dit
        self.action_dit = action_dit
        self.context_encoder = context_encoder
        self.mot = mot
        self.video_scheduler = video_scheduler
        self.action_scheduler = action_scheduler
        self.independent_timesteps = bool(independent_timesteps)
        self.lambda_video = float(lambda_video)
        self.lambda_action = float(lambda_action)
        self.default_num_future_frames = default_num_future_frames
        self.max_main_slots = int(max_main_slots)
        self.max_wrist_slots = int(max_wrist_slots)
        self.camera_rope_slot_stride = int(camera_rope_slot_stride)
        self.visual_encoder_type = str(visual_encoder_type).lower()
        if self.visual_encoder_type not in ("wan_vae", "dinov3"):
            raise ValueError(
                "visual_encoder_type must be 'wan_vae' or 'dinov3', got "
                f"{visual_encoder_type!r}."
            )
        self.visual_encoder_metadata = dict(visual_encoder_metadata or {})
        self.future_visual_target = self.visual_encoder_metadata.get('future_target', 'rgb')
        if self.future_visual_target not in ('rgb', 'ldc_edge'):
            raise ValueError(f'Unsupported future visual target: {self.future_visual_target}')
        if self.future_visual_target != 'rgb' and self.visual_encoder_type != 'wan_vae':
            raise ValueError('The LDC target experiment requires native Wan-VAE features.')
        self.temporal_downsample_factor = int(
            (self.visual_encoder_metadata.get("future", {}) or {}).get(
                "temporal_downsample_factor", 4,
            )
        )
        self.current_rgb_conditioning = current_rgb_conditioning
        if current_rgb_conditioning not in ("self_attention", "cross_attention"):
            raise ValueError(f"Unsupported RGB conditioning: {current_rgb_conditioning}")
        self.explicit_geometry = dict(explicit_geometry or {})
        if self.explicit_geometry and current_rgb_conditioning != "cross_attention":
            raise ValueError("Explicit geometry requires RGB cross-attention.")
        # Edge-DINO: the video tokens are DINOv3 features of LDC edge maps (current frame and
        # future target) and the RGB context is the DINOv3 feature grid of the current RGB frame.
        self.edge_dino = bool(self.explicit_geometry) and self.visual_encoder_type == "dinov3"
        if self.edge_dino and self.explicit_geometry.get("modalities") != "edge":
            raise ValueError("DINOv3 explicit geometry supports Edge only.")
        self.rgb_context = None
        # explicit_geometry.rgb_context: false builds the model without the RGB cross-attention context (the
        # RGB-token baseline, whose video tokens already are the RGB features; also an Edge model without appearance).
        if current_rgb_conditioning == "cross_attention" and self.explicit_geometry.get("rgb_context", True):
            if video_dit.frame0_projection is not None or (
                    self.visual_encoder_type != "wan_vae" and not self.edge_dino):
                raise ValueError("RGB cross-attention requires native Wan-VAE patching or Edge-DINO features.")
            rgb_channels = None
            if self.explicit_geometry:
                rgb_channels = video_dit.patch_embedding.in_channels if self.edge_dino else 16
            self.rgb_context = RGBContextTokens(
                video_dit.patch_embedding, self.max_main_slots + self.max_wrist_slots,
                rgb_channels=rgb_channels,
            )
        # Occupancy-based token dropping: keep the K patches per camera whose clean
        # current geometry latent differs most from the latent of a blank (no-edge) map.
        # The same patch positions are kept in every future frame; dropped tokens are
        # removed from the transformer and excluded from the video loss.
        self.token_keep = dict(token_keep or {})
        self.token_keep_ratio = None
        if self.token_keep:
            ratio = float(self.token_keep["ratio"])
            if not 0.0 < ratio < 1.0:
                raise ValueError(f"token_keep.ratio must be in (0, 1), got {ratio}.")
            if not self.explicit_geometry or self.explicit_geometry.get("modalities") != "edge":
                raise ValueError("token_keep currently requires explicit Edge geometry.")
            if "blank_latent" in self.token_keep:
                reference = torch.as_tensor(self.token_keep["blank_latent"], dtype=torch.float32)
                if reference.ndim != 3 or reference.shape[0] != video_dit.patch_embedding.in_channels:
                    raise ValueError(f"Invalid blank latent shape {tuple(reference.shape)}.")
                self.register_buffer("token_keep_blank_latent", reference, persistent=True)
            elif self.token_keep.get("score") not in REFERENCE_FREE_KEEP_SCORES:
                raise ValueError(f"token_keep needs a blank latent unless score is one of {REFERENCE_FREE_KEEP_SCORES}.")
            if self.token_keep.get("score") == "grid" and ratio not in (0.5, 0.25):
                raise ValueError("token_keep.score=grid is a checkerboard (ratio 0.5) or one patch per 2x2 block "
                                 "(ratio 0.25).")
            if self.token_keep.get("score") == "action_attention":
                layer = int(self.token_keep.get("layer", 2))
                if not 1 <= layer < len(video_dit.blocks):
                    raise ValueError(f"token_keep.layer must be in [1, {len(video_dit.blocks)}), got {layer}.")
                self.token_keep["layer"] = layer
            if self.token_keep.get("score") == "structure":
                share = float(self.token_keep.get("current_share", 0.5))
                if not 0.0 < share < 1.0:
                    raise ValueError(f"token_keep.current_share must be in (0, 1), got {share}.")
                if float(self.token_keep.get("empty_threshold", 0.003)) < 0.0:
                    raise ValueError("token_keep.empty_threshold must be non-negative.")
                if int(self.token_keep.get("ring", 1)) < 0:
                    raise ValueError("token_keep.ring must be non-negative.")
                if any(key in self.token_keep for key in ("allocation", "prune_ratio", "dense_ratio")):
                    raise ValueError("token_keep.score=structure has its own allocation (one budget over all cameras); "
                                     "allocation, prune_ratio and dense_ratio do not apply.")
                if video_dit.frame0_projection is not None or tuple(video_dit.patch_size) != (1, 1, 1):
                    raise ValueError("token_keep.score=structure needs one token per feature patch in every frame "
                                     "(patch_size [1,1,1], no frame0_patch_size): the occupancy is per patch.")
            allocation = self.token_keep.get("allocation", "per_camera")
            if allocation not in ("per_camera", "joint"):
                raise ValueError(f"token_keep.allocation must be per_camera or joint, got {allocation!r}.")
            prune_ratio = self.token_keep.get("prune_ratio")
            dense_ratio = self.token_keep.get("dense_ratio")
            if ((allocation == "joint" or prune_ratio is not None or dense_ratio is not None)
                    and self.token_keep.get("score") not in PER_PATCH_KEEP_SCORES):
                raise ValueError("token_keep.allocation=joint, prune_ratio and dense_ratio need a per-patch score "
                                 f"{PER_PATCH_KEEP_SCORES}.")
            if prune_ratio is not None:
                if not ratio < float(prune_ratio) < 1.0:
                    raise ValueError(f"token_keep.prune_ratio must be in (ratio, 1), got {prune_ratio}.")
                if allocation == "joint":
                    raise ValueError("token_keep.prune_ratio (drop, then merge) is per camera; use allocation=per_camera.")
            if dense_ratio is not None:
                if not 0.0 < float(dense_ratio) < ratio:
                    raise ValueError(f"token_keep.dense_ratio must be in (0, ratio), got {dense_ratio}.")
                if allocation == "joint" or prune_ratio is not None:
                    raise ValueError("token_keep.dense_ratio (merge, nothing dropped) is per camera and excludes "
                                     "prune_ratio and allocation=joint.")
            self.token_keep_ratio = ratio
        # Multi-scale video tokens (global / regular / detail), see miniwam/multiscale_tokens.py.
        self.multiscale = None
        if multiscale:
            if self.token_keep:
                raise ValueError("multiscale and token_keep are mutually exclusive.")
            if not self.explicit_geometry or self.explicit_geometry.get("modalities") != "edge":
                raise ValueError("multiscale tokens currently require explicit Edge geometry.")
            from .multiscale_tokens import MultiScaleTokens
            self.multiscale = MultiScaleTokens(
                video_dit, multiscale["train_cells"], multiscale["eval_cells"],
                multiscale.get("eval_rule", "occupancy"), multiscale.get("uniform_fraction", 0.5),
                grid_cells=(int(torch.as_tensor(multiscale["blank_latent"]).shape[-2]) // 4)
                * (int(torch.as_tensor(multiscale["blank_latent"]).shape[-1]) // 4),
                score_loss_weight=multiscale.get("score_loss_weight", 1.0),
            )
            reference = torch.as_tensor(multiscale["blank_latent"], dtype=torch.float32)
            if reference.ndim != 3 or reference.shape[0] != video_dit.patch_embedding.in_channels:
                raise ValueError(f"Invalid blank latent shape {tuple(reference.shape)}.")
            self.register_buffer("multiscale_blank_latent", reference, persistent=True)
        # Appearance binding (explicit_geometry.binding, see models/binding.py): the RGB features of the current
        # frame are added to the Edge tokens of the same camera and patch instead of forming a cross-attention
        # context; training adds alternating masking and the appearance-conservation loss.
        self.binding = None
        if self.explicit_geometry.get("binding") is not None:
            if not self.edge_dino or self.explicit_geometry.get("token_features", "edge") != "edge":
                raise ValueError("explicit_geometry.binding requires the Edge-DINO model with edge video tokens.")
            if self.rgb_context is not None:
                raise ValueError("explicit_geometry.binding replaces the RGB cross-attention context: "
                                 "set explicit_geometry.rgb_context: false.")
            if self.token_keep or self.multiscale is not None or video_dit.frame0_projection is not None:
                raise ValueError("explicit_geometry.binding supports the unreduced token layout only "
                                 "(no token_keep, multiscale or frame0_patch_size).")
            self.binding = AppearanceBinding(
                video_dit.patch_embedding.in_channels, video_dit.hidden_dim, len(video_dit.blocks),
                self.explicit_geometry["binding"],
            )
        # Content memory (explicit_geometry.memory, see models/memory.py): the RGB features of an EARLIER frame of
        # the episode (head camera) are appended to the video tokens as a clean memory frame; the current RGB frame
        # is never an input. Training adds the recall and carry losses.
        self.memory = None
        if self.explicit_geometry.get("memory") is not None:
            if not self.edge_dino or self.explicit_geometry.get("token_features", "edge") != "edge":
                raise ValueError("explicit_geometry.memory requires the Edge-DINO model with edge video tokens.")
            if self.rgb_context is not None or self.binding is not None:
                raise ValueError("explicit_geometry.memory replaces the RGB cross-attention context and the "
                                 "appearance binding: set explicit_geometry.rgb_context: false and remove binding.")
            if self.multiscale is not None or video_dit.frame0_projection is not None:
                raise ValueError("explicit_geometry.memory does not support multiscale or frame0_patch_size.")
            # MiniWAM_memred (2026-12-08): the camera (edge) tokens may be reduced by ToMe merging or by
            # action-attention pruning; the memory frame itself always keeps all its patches (it is the RGB
            # condition, like the unreduced RGB context of the Edge 50% grid models).
            # MiniWAM_sparse (2026-12-12): also token_keep.score=structure (one budget over all cameras).
            if self.token_keep and (self.token_keep.get("score") not in ("tome", "action_attention", "structure")
                                    or self.token_keep.get("dense_ratio") is not None
                                    or self.token_keep.get("prune_ratio") is not None
                                    or self.token_keep.get("allocation", "per_camera") != "per_camera"):
                raise ValueError("explicit_geometry.memory supports token_keep.score tome, action_attention or "
                                 "structure only (no allocation / dense_ratio / prune_ratio).")
            self.memory = ContentMemory(
                video_dit.patch_embedding.in_channels, video_dit.hidden_dim, self.explicit_geometry["memory"],
            )
            if self.memory.read_layer is not None and self.memory.read_layer >= len(video_dit.blocks):
                raise ValueError(f"memory.read.layer must be below the number of blocks ({len(video_dit.blocks)}), "
                                 f"got {self.memory.read_layer}.")
        self.model_architecture = "native"
        self._global_step = 0

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def forward(
        self,
        actions: Optional[torch.Tensor] = None,
        text_embeds: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        action_is_pad: Optional[torch.Tensor] = None,
        z_t_main: Optional[torch.Tensor] = None,
        z_fwd_main: Optional[torch.Tensor] = None,
        main_present: Optional[torch.Tensor] = None,
        z_t_wrist: Optional[torch.Tensor] = None,
        z_fwd_wrist: Optional[torch.Tensor] = None,
        wrist_present: Optional[torch.Tensor] = None,
        z_rgb_main: Optional[torch.Tensor] = None,
        z_rgb_wrist: Optional[torch.Tensor] = None,
        token_score_main: Optional[torch.Tensor] = None,
        token_score_wrist: Optional[torch.Tensor] = None,
        z_rgb_fwd_main: Optional[torch.Tensor] = None,
        z_rgb_fwd_wrist: Optional[torch.Tensor] = None,
        z_mem_main: Optional[torch.Tensor] = None,
        memory_age: Optional[torch.Tensor] = None,
        z_mem_edge_main: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        return self.training_loss(
            actions=actions,
            text_embeds=text_embeds,
            text_mask=text_mask,
            proprio=proprio,
            action_is_pad=action_is_pad,
            z_t_main=z_t_main,
            z_fwd_main=z_fwd_main,
            main_present=main_present,
            z_t_wrist=z_t_wrist,
            z_fwd_wrist=z_fwd_wrist,
            wrist_present=wrist_present,
            z_rgb_main=z_rgb_main, z_rgb_wrist=z_rgb_wrist,
            token_score_main=token_score_main, token_score_wrist=token_score_wrist,
            z_rgb_fwd_main=z_rgb_fwd_main, z_rgb_fwd_wrist=z_rgb_fwd_wrist,
            z_mem_main=z_mem_main, memory_age=memory_age, z_mem_edge_main=z_mem_edge_main,
        )

    @staticmethod
    def _apply_token_presence_to_mask(
        base_mask: torch.Tensor,
        token_present: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len = token_present.shape
        mask = base_mask.unsqueeze(0).expand(batch_size, -1, -1).clone()
        key_present = token_present.unsqueeze(1).expand(-1, seq_len, -1)
        query_present = token_present.unsqueeze(2).expand(-1, -1, seq_len)
        mask = mask & key_present & query_present
        absent = ~token_present
        if absent.any():
            eye = torch.eye(seq_len, dtype=torch.bool, device=token_present.device).unsqueeze(0)
            mask = torch.where(absent.unsqueeze(2), eye.expand(batch_size, -1, -1), mask)
        return mask.unsqueeze(1)

    def _compose_slots(
        self,
        z_t_main: torch.Tensor,
        z_fwd_main: torch.Tensor,
        main_present: torch.Tensor,
        z_t_wrist: torch.Tensor,
        z_fwd_wrist: torch.Tensor,
        wrist_present: torch.Tensor,
    ) -> dict:
        z_t_main, z_fwd_main = self._canonicalize_role_features(
            z_t_main, z_fwd_main, "main",
        )
        z_t_wrist, z_fwd_wrist = self._canonicalize_role_features(
            z_t_wrist, z_fwd_wrist, "wrist",
        )
        for name, tensor in {
            "z_t_main": z_t_main,
            "z_fwd_main": z_fwd_main,
            "z_t_wrist": z_t_wrist,
            "z_fwd_wrist": z_fwd_wrist,
        }.items():
            if tensor is None or tensor.ndim != 6:
                raise ValueError(f"`{name}` must be [B,V,C,T,H,W], got {None if tensor is None else tuple(tensor.shape)}")
        if main_present.shape != z_t_main.shape[:2]:
            raise ValueError(f"`main_present` must be {tuple(z_t_main.shape[:2])}, got {tuple(main_present.shape)}")
        if wrist_present.shape != z_t_wrist.shape[:2]:
            raise ValueError(f"`wrist_present` must be {tuple(z_t_wrist.shape[:2])}, got {tuple(wrist_present.shape)}")
        num_main_slots = int(z_t_main.shape[1])
        num_wrist_slots = int(z_t_wrist.shape[1])
        if num_main_slots < 1 or num_main_slots > self.max_main_slots:
            raise ValueError(
                f"Main camera slot count {num_main_slots} is outside [1, {self.max_main_slots}]."
            )
        if num_wrist_slots < 0 or num_wrist_slots > self.max_wrist_slots:
            raise ValueError(
                f"Wrist camera slot count {num_wrist_slots} is outside [0, {self.max_wrist_slots}]."
            )
        z_t_slots = torch.cat([z_t_main, z_t_wrist], dim=1)
        z_fwd_slots = torch.cat([z_fwd_main, z_fwd_wrist], dim=1)
        slot_present = torch.cat([main_present, wrist_present], dim=1).to(
            device=z_t_slots.device, dtype=torch.bool,
        )
        if not bool(slot_present.any().item()):
            raise ValueError("Multiview direct-feature batch has no present camera slots.")
        return {
            "z_t_slots": z_t_slots,
            "z_fwd_slots": z_fwd_slots,
            "z_video": torch.cat([z_t_slots, z_fwd_slots], dim=3),
            "slot_present": slot_present,
            "slot_ids": tuple(range(num_main_slots)) + tuple(
                self.max_main_slots + slot for slot in range(num_wrist_slots)
            ),
            "num_main_slots": num_main_slots,
            "num_wrist_slots": num_wrist_slots,
        }

    def _canonicalize_role_features(
        self,
        z_t: torch.Tensor,
        z_fwd: torch.Tensor,
        role: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert one camera role to ``[B,V,C,T,H,W]``.

        Wan caches already use the channel-first video layout. DINO caches and
        online features use patch-token layouts ``[B,V,N,D]`` and
        ``[B,V,T,N,D]``; those are reshaped without pooling or projection.
        """
        if z_t is None or z_fwd is None:
            return z_t, z_fwd
        expected_future = int(self.default_num_future_frames or 0)
        if self.visual_encoder_type == "wan_vae":
            if z_t.ndim != 6 or z_fwd.ndim != 6:
                raise ValueError(
                    f"Direct Wan {role} features must be [B,V,C,1,H,W] and "
                    f"[B,V,C,T,H,W], got {tuple(z_t.shape)} and {tuple(z_fwd.shape)}."
                )
            if z_t.shape[3] != 1:
                raise ValueError(
                    f"Direct Wan {role} current features must contain one frame, "
                    f"got T={z_t.shape[3]}."
                )
            return z_t, z_fwd

        if z_t.ndim != 4 or z_fwd.ndim != 5:
            raise ValueError(
                f"Direct DINOv3 {role} features must be [B,V,N,D] and "
                f"[B,V,T,N,D], got {tuple(z_t.shape)} and {tuple(z_fwd.shape)}."
            )
        if z_t.shape[:2] != z_fwd.shape[:2]:
            raise ValueError(
                f"Direct DINOv3 {role} current/future batch-slot shapes differ: "
                f"{tuple(z_t.shape[:2])} vs {tuple(z_fwd.shape[:2])}."
            )
        num_patches, feature_dim = int(z_t.shape[2]), int(z_t.shape[3])
        if z_fwd.shape[3:] != z_t.shape[2:]:
            raise ValueError(
                f"Direct DINOv3 {role} future patch shape must be "
                f"{tuple(z_t.shape[2:])}, got {tuple(z_fwd.shape[3:])}."
            )
        patch_side = int(num_patches**0.5)
        if patch_side * patch_side != num_patches:
            raise ValueError(
                f"Direct DINOv3 requires a square patch grid, got N={num_patches}."
            )
        input_size = int(self.visual_encoder_metadata.get("input_size", 224))
        backbone_patch = int(self.visual_encoder_metadata.get("patch_size", 16))
        expected_side = input_size // backbone_patch
        if patch_side != expected_side:
            raise ValueError(
                "Direct DINOv3 patch grid does not match the configured backbone: "
                f"expected {expected_side}x{expected_side} from input_size={input_size} and "
                f"patch_size={backbone_patch}, got {patch_side}x{patch_side}."
            )
        expected_dim = int(self.video_dit.in_channels)
        if feature_dim != expected_dim or int(self.video_dit.out_channels) != expected_dim:
            raise ValueError(
                "Direct DINOv3 feature channels must match VideoDiT input/output channels: "
                f"features={feature_dim}, input={self.video_dit.in_channels}, "
                f"output={self.video_dit.out_channels}."
            )
        actual_future = int(z_fwd.shape[2])
        if expected_future and actual_future != expected_future:
            raise ValueError(
                f"Direct DINOv3 expects all {expected_future} native future feature frames, "
                f"got {actual_future} for {role}."
            )
        z_t_grid = z_t.reshape(
            *z_t.shape[:2], patch_side, patch_side, feature_dim,
        ).permute(0, 1, 4, 2, 3).unsqueeze(3).contiguous()
        z_fwd_grid = z_fwd.reshape(
            *z_fwd.shape[:3], patch_side, patch_side, feature_dim,
        ).permute(0, 1, 5, 2, 3, 4).contiguous()
        return z_t_grid, z_fwd_grid

    def _pre_video_slots(
        self,
        z_video: torch.Tensor,
        timestep: torch.Tensor,
        text_ctx: torch.Tensor,
        ctx_mask: torch.Tensor,
        slot_ids: tuple[int, ...],
    ) -> dict:
        if z_video.ndim != 6:
            raise ValueError(f"`z_video` must be [B,V,C,T,H,W], got {tuple(z_video.shape)}")
        batch_size, num_slots = z_video.shape[:2]
        if len(slot_ids) != num_slots:
            raise ValueError(
                f"slot_ids must contain one ID per camera slot ({num_slots}), got {slot_ids}."
            )
        flat_video = z_video.reshape(batch_size * num_slots, *z_video.shape[2:])
        timestep_flat = timestep.repeat_interleave(num_slots)
        context_flat = text_ctx.repeat_interleave(num_slots, dim=0)
        mask_flat = ctx_mask.repeat_interleave(num_slots, dim=0)
        flat_pre = self.video_dit.pre_dit(
            flat_video, timestep_flat, context_flat, mask_flat,
            clean_first_frame=self.rgb_context is None or bool(self.explicit_geometry),
        )
        seq_len = flat_pre["tokens"].shape[1]
        grouped_context_mask = flat_pre["context_mask"].reshape(
            batch_size, num_slots * seq_len, ctx_mask.shape[1],
        )
        meta = flat_pre["meta"]
        grid_width = max(
            int(meta["grid_size"][2]), int(meta.get("current_grid_size", meta["grid_size"])[2]),
        )
        if grid_width > self.camera_rope_slot_stride:
            raise ValueError(
                "Camera grid width exceeds the configured tiled-RoPE stride: "
                f"video_width={grid_width}, stride={self.camera_rope_slot_stride}."
            )
        freqs = torch.cat([
            self.video_dit._build_3d_rope_freqs(
                meta["grid_size"], z_video.device,
                w_offset=slot_id * self.camera_rope_slot_stride, t_offset=1,
            ) if self.rgb_context is not None and not self.explicit_geometry else self.video_dit.rope_freqs(
                meta, z_video.device, w_offset=slot_id * self.camera_rope_slot_stride,
            )
            for slot_id in slot_ids
        ], dim=0)
        return {
            "flat": flat_pre,
            "tokens": flat_pre["tokens"].reshape(batch_size, num_slots * seq_len, -1),
            "freqs": freqs,
            "t_mod": flat_pre["t_mod"].reshape(batch_size, num_slots * seq_len, 6, -1),
            "context": text_ctx,
            "context_mask": grouped_context_mask,
            "tokens_per_slot": seq_len,
            "tokens_per_frame": int(meta["tokens_per_frame"]),
            "current_tokens_per_slot": int(meta["num_current_tokens"]),
            "num_slots": num_slots,
            "slot_ids": slot_ids,
        }

    def _post_video_slots(self, tokens: torch.Tensor, pre: dict) -> torch.Tensor:
        batch_size = tokens.shape[0]
        num_slots = int(pre["num_slots"])
        seq_len = int(pre["tokens_per_slot"])
        flat_tokens = tokens.reshape(batch_size * num_slots, seq_len, -1)
        flat_video = self.video_dit.post_dit(flat_tokens, pre["flat"])
        return flat_video.reshape(batch_size, num_slots, *flat_video.shape[1:])

    @staticmethod
    def _video_token_present(slot_present: torch.Tensor, tokens_per_slot: int) -> torch.Tensor:
        return slot_present.unsqueeze(-1).expand(-1, -1, tokens_per_slot).reshape(
            slot_present.shape[0], -1,
        )

    def _build_video_action_mask(
        self,
        num_slots: int,
        tokens_per_slot: int,
        tokens_per_frame: int,
        action_seq_len: int,
        device: torch.device,
        current_tokens_per_slot: Optional[int] = None,
        memory_tokens: int = 0,
    ) -> torch.Tensor:
        # Token order: [camera slots | memory tokens (content memory, models/memory.py) | action tokens].
        slot_seq_len = num_slots * tokens_per_slot
        video_seq_len = slot_seq_len + memory_tokens
        total = video_seq_len + action_seq_len
        mask = torch.zeros((total, total), dtype=torch.bool, device=device)
        num_current = tokens_per_frame if current_tokens_per_slot is None else current_tokens_per_slot
        z0_indices, future_indices = [], []
        for slot in range(num_slots):
            start = slot * tokens_per_slot
            z0_indices.extend(range(start, start + num_current))
            future_indices.extend(range(start + num_current, start + tokens_per_slot))
        z0_idx = torch.tensor(z0_indices, dtype=torch.long, device=device)
        future_idx = torch.tensor(future_indices, dtype=torch.long, device=device)
        video_idx = torch.arange(video_seq_len, dtype=torch.long, device=device)
        action_idx = torch.arange(video_seq_len, total, dtype=torch.long, device=device)

        if z0_idx.numel() > 0:
            mask[z0_idx[:, None], z0_idx[None, :]] = True
        if memory_tokens:
            # Memory tokens see only each other (they do not depend on the current observation); the current
            # tokens read them, and the rows of the future and action tokens already cover all video tokens.
            memory_idx = torch.arange(slot_seq_len, video_seq_len, dtype=torch.long, device=device)
            mask[memory_idx[:, None], memory_idx[None, :]] = True
            if z0_idx.numel() > 0:
                mask[z0_idx[:, None], memory_idx[None, :]] = True
        if future_idx.numel() > 0:
            mask[future_idx[:, None], video_idx[None, :]] = True
        mask[action_idx[:, None], action_idx[None, :]] = True

        if future_idx.numel() > 0:
            mask[future_idx[:, None], action_idx[None, :]] = True
        mask[action_idx[:, None], video_idx[None, :]] = True
        return mask

    def _compute_action_loss(
        self,
        pred_action: torch.Tensor,
        target_action: torch.Tensor,
        timestep_action: torch.Tensor,
        action_is_pad: Optional[torch.Tensor],
    ) -> torch.Tensor:
        action_loss_per_token = F.mse_loss(
            pred_action.float(), target_action.float(), reduction="none",
        ).mean(dim=2)
        if action_is_pad is not None:
            valid = (~action_is_pad).to(
                device=action_loss_per_token.device,
                dtype=action_loss_per_token.dtype,
            )
            valid_sum = valid.sum(dim=1).clamp(min=1.0)
            action_loss_per_sample = (action_loss_per_token * valid).sum(dim=1) / valid_sum
        else:
            action_loss_per_sample = action_loss_per_token.mean(dim=1)
        action_weight = self.action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device,
            dtype=action_loss_per_sample.dtype,
        )
        return (action_loss_per_sample * action_weight).mean()

    def _compute_video_loss(
        self,
        pred_video: torch.Tensor,
        target_video: torch.Tensor,
        timestep_video: torch.Tensor,
        slot_present: torch.Tensor,
        keep_mask: Optional[torch.Tensor] = None,
        pooled: bool = False,
    ) -> torch.Tensor:
        pred_future = pred_video[:, :, :, 1:]
        target_future = target_video[:, :, :, 1:]
        squared = F.mse_loss(pred_future.float(), target_future.float(), reduction="none")
        if pooled:
            # token_keep.score=structure: one mean over the instantiated future positions of all present cameras
            # (a camera may have few or none of them; a per-camera mean would weight its few positions up).
            weight = (keep_mask[:, :, None, None] & slot_present.to(keep_mask.device)[:, :, None, None, None, None])
            weight = weight.to(squared.dtype).expand_as(squared)
            loss_per_sample = (squared * weight).sum(dim=(1, 2, 3, 4, 5)) / weight.sum(
                dim=(1, 2, 3, 4, 5)).clamp(min=1.0)
            weight = self.video_scheduler.training_weight(timestep_video).to(
                loss_per_sample.device, dtype=loss_per_sample.dtype)
            return (loss_per_sample * weight).mean()
        if keep_mask is None:
            loss_per_slot = squared.mean(dim=(2, 3, 4, 5))
        else:
            # keep_mask: [B,S,H,W] at latent resolution; average over kept positions only.
            weight = keep_mask[:, :, None, None].to(squared.dtype).expand_as(squared)
            loss_per_slot = (squared * weight).sum(dim=(2, 3, 4, 5)) / weight.sum(
                dim=(2, 3, 4, 5)).clamp(min=1.0)
        valid = slot_present.to(device=loss_per_slot.device, dtype=loss_per_slot.dtype)
        loss_per_sample = (loss_per_slot * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        weight = self.video_scheduler.training_weight(timestep_video).to(
            loss_per_sample.device,
            dtype=loss_per_sample.dtype,
        )
        return (loss_per_sample * weight).mean()

    def _run_video_action_mot(
        self,
        video_pre: dict,
        action_pre: dict,
        attention_mask: torch.Tensor,
        layer_hook=None,
        mot_cache: Optional[dict] = None,
        inject_all: Optional[dict] = None,
    ) -> Dict[str, torch.Tensor]:
        if mot_cache is not None:
            if layer_hook is not None:
                raise ValueError("Inference caching does not support in-network token pruning.")
            return self._run_cached_mot(video_pre, action_pre, attention_mask, mot_cache, inject_all)
        extra = {} if layer_hook is None else {"layer_hook": layer_hook}
        if inject_all is not None:
            extra["inject_all"] = inject_all
        return self.mot(
            **extra,
            embeds_all={"video": video_pre["tokens"], "action": action_pre["tokens"]},
            attention_mask=attention_mask,
            freqs_all={"video": video_pre["freqs"], "action": action_pre["freqs"]},
            context_all={
                "video": {"context": video_pre["context"], "mask": video_pre["context_mask"]},
                "action": {"context": action_pre["context"], "mask": action_pre["context_mask"]},
            },
            t_mod_all={"video": video_pre["t_mod"], "action": action_pre["t_mod"]},
        )

    def _run_cached_mot(self, video_pre: dict, action_pre: dict, attention_mask: torch.Tensor, cache: dict,
                        inject_all: Optional[dict] = None):
        """Exact inference caching across denoising steps (see MoT.forward_replay).

        The first call records the clean current-frame tokens of every slot and the context keys/values;
        later calls of the same `infer` run only the future-frame and action tokens.
        """
        tokens = video_pre["tokens"]
        if "layers" not in cache:
            per_slot, current = int(video_pre["tokens_per_slot"]), int(video_pre["current_tokens_per_slot"])
            static = (torch.arange(int(video_pre["num_slots"]), device=tokens.device)[:, None] * per_slot
                      + torch.arange(current, device=tokens.device)[None, :]).flatten()
            memory_tokens = int(video_pre.get("memory_tokens", 0))
            if memory_tokens:
                first = int(video_pre["num_slots"]) * per_slot
                static = torch.cat((static, torch.arange(first, first + memory_tokens, device=tokens.device)))
            cache["static"] = {"video": static}
            record = getattr(self.mot, "forward_record_compiled", None) or self.mot.forward_record
            out, layers, static_out = record(
                embeds_all={"video": tokens, "action": action_pre["tokens"]},
                attention_mask=attention_mask,
                freqs_all={"video": video_pre["freqs"], "action": action_pre["freqs"]},
                context_all={
                    "video": {"context": video_pre["context"], "mask": video_pre["context_mask"]},
                    "action": {"context": action_pre["context"], "mask": action_pre["context_mask"]},
                },
                t_mod_all={"video": video_pre["t_mod"], "action": action_pre["t_mod"]},
                static=cache["static"],
                **({} if inject_all is None else {"inject_all": inject_all}),
            )
            # Own copies: outputs of a CUDA-graph step live in its memory pool.
            cache["layers"] = [{"k": [t.clone() for t in e["k"]], "v": [t.clone() for t in e["v"]],
                                "ctx": {n: (k.clone(), v.clone()) for n, (k, v) in e["ctx"].items()}} for e in layers]
            cache["static_out"] = {n: t.clone() for n, t in static_out.items()}
            out = {n: t.clone() for n, t in out.items()}
            cache["mask"], cache["dynamic"] = self.mot.replay_layout(
                attention_mask, {"video": tokens.shape[1], "action": action_pre["tokens"].shape[1]},
                cache["static"], self.mot.expert_order)
            cache["video_len"] = tokens.shape[1]
            return out
        if tokens.shape[1] != cache["video_len"]:
            raise RuntimeError("The video token layout changed between denoising steps; caching needs a static selection.")
        dyn = cache["dynamic"]["video"]
        freqs = video_pre["freqs"]
        freqs = freqs[dyn] if freqs.ndim == 3 else freqs[:, dyn]
        replay = getattr(self.mot, "forward_replay_compiled", None) or self.mot.forward_replay
        out = replay(
            embeds_all={"video": tokens[:, dyn], "action": action_pre["tokens"]},
            attention_mask=cache["mask"],
            freqs_all={"video": freqs, "action": action_pre["freqs"]},
            context_all={
                "video": {"context": video_pre["context"], "mask": video_pre["context_mask"][:, dyn]},
                "action": {"context": action_pre["context"], "mask": action_pre["context_mask"]},
            },
            t_mod_all={"video": video_pre["t_mod"][:, dyn], "action": action_pre["t_mod"]},
            kv_cache=cache,
        )
        full = tokens.new_empty(tokens.shape[0], tokens.shape[1], out["video"].shape[-1])
        full[:, cache["static"]["video"]] = cache["static_out"]["video"]
        full[:, dyn] = out["video"]
        return {"video": full, "action": out["action"]}

    def _token_scores(self, main, wrist):
        """[B,S,P] external patch scores in slot order (main slots, then wrist slots)."""
        if self.multiscale is not None:
            # Per-cell change labels for the multiscale `change` rule (training only).
            if main is None or wrist is None:
                return None
            return torch.cat((main, wrist), dim=1).to(device=self.device, dtype=torch.float32)
        if self.token_keep.get("score", "blank_distance") not in ("external", "structure"):
            return None
        if main is None or wrist is None:
            raise ValueError(f"token_keep.score={self.token_keep['score']} requires token_score_main/wrist "
                             "(Edge occupancy of the current frame).")
        return torch.cat((main, wrist), dim=1).to(device=self.device, dtype=torch.float32)

    def _multiscale_selection(self, current: torch.Tensor, num_main: int, change_label=None, generator=None):
        """Choose the detail cells once per forward/inference call.

        current: [B,S,C,H,W] clean current Edge latents. Returns (cells, valid, change_logits);
        change_logits is None unless a slot uses the `change` rule.
        """
        ms = self.multiscale
        roles = [0 if slot < num_main else 1 for slot in range(current.shape[1])]
        occupancy = ms.cell_scores(current, self.multiscale_blank_latent)
        logits = ms.predict_change(current) if ms.change_scorer is not None else None
        if self.training:
            rules, change = ms.eval_rule, change_label
            if "change" in rules and change is None:
                raise ValueError("multiscale rule `change` needs token_score_main/wrist (per-cell change labels) in training.")
        else:
            rules = ms.eval_settings()[1]
            change = None if logits is None else logits.softmax(-1)
        scores = ms.ranking(occupancy, change if "change" in rules else None, roles, rules)
        cells, valid = ms.select(scores, self.training, generator=generator, roles=roles)
        return cells, valid, logits

    def _change_score_loss(self, logits, label, num_main, slot_present):
        """Soft cross-entropy between predicted and true per-cell change, on slots that use the rule."""
        ms = self.multiscale
        use = torch.tensor([ms.eval_rule[0 if slot < num_main else 1] == "change" for slot in range(logits.shape[1])],
                           device=logits.device)
        label = label.float().clamp(min=0)
        total = label.sum(-1)
        weight = (use[None] & slot_present.to(logits.device) & (total > 1e-6)).float()
        target = label / total.clamp(min=1e-6)[..., None]
        loss = -(target * logits.log_softmax(-1)).sum(-1)
        loss = (loss * weight).sum() / weight.sum().clamp(min=1.0)
        with torch.no_grad():
            k = min(6, logits.shape[-1])
            cover = target.gather(-1, logits.topk(k, -1).indices).sum(-1)
            cover = (cover * weight).sum() / weight.sum().clamp(min=1.0)
        return loss, cover

    def _internal_keep_scores(self, batch_size, num_slots, grid_h, grid_w, generator=None):
        """[B,S,P] scores for the input-independent baselines token_keep.score=random|grid."""
        score = self.token_keep.get("score")
        if score == "grid":
            rows = torch.arange(grid_h, device=self.device)[:, None]
            cols = torch.arange(grid_w, device=self.device)[None, :]
            if self.token_keep_ratio == 0.25:
                if grid_h % 2 or grid_w % 2:
                    raise ValueError(f"token_keep.score=grid at ratio 0.25 needs an even patch grid, got {grid_h}x{grid_w}.")
                pattern = ((rows % 2 == 0) & (cols % 2 == 0)).float().flatten()      # top-left of every 2x2 block
            else:
                pattern = ((rows + cols) % 2 == 0).float().flatten()
            return pattern.expand(batch_size, num_slots, -1)
        if score == "random":
            if generator is None:
                return torch.rand(batch_size, num_slots, grid_h * grid_w, device=self.device)
            return torch.rand(batch_size, num_slots, grid_h * grid_w, generator=generator, device="cpu").to(self.device)
        raise ValueError(f"token_keep.score={score!r} has no internal scores.")

    @staticmethod
    def _bipartite_merge_groups(features: torch.Tensor, keep: int):
        """ToMe bipartite soft matching: [N,P,C] -> (assign [N,P] in [0,keep), rep [N,keep]).

        Each round splits the current tokens alternately into A/B, matches every A token to its most
        similar B token (cosine), and merges the best-matched A tokens into their B partner; the merged
        features are size-weighted means. `rep` is one original member per group (its RoPE position).
        A round can merge at most its A tokens, so the removal is split into the fewest equal rounds
        (at least two) that fit: two at ratio 0.5, three at 0.25.
        """
        n, p, c = features.shape
        remove = p - keep
        num_rounds = 2
        while True:
            rounds = [remove // num_rounds] * num_rounds
            for i in range(remove % num_rounds):
                rounds[num_rounds - 1 - i] += 1
            m, fits = p, True
            for r in rounds:
                fits &= r <= (m + 1) // 2
                m -= r
            if fits:
                break
            num_rounds += 1
        device = features.device
        x = F.normalize(features.float(), dim=-1)
        size = torch.ones(n, p, device=device)
        assign = torch.arange(p, device=device).expand(n, p)
        rep = torch.arange(p, device=device).expand(n, p)
        for r in rounds:
            m = x.shape[1]
            a, b = x[:, 0::2], x[:, 1::2]
            ma, mb = a.shape[1], b.shape[1]
            if r > ma:
                raise ValueError(f"Cannot merge {r} of {ma} A tokens.")
            value, best = (a @ b.transpose(1, 2)).max(dim=-1)            # [N,Ma]
            order = value.argsort(dim=-1, descending=True)
            merged, unmerged = order[:, :r], order[:, r:]
            new_a = torch.empty(n, ma, dtype=torch.long, device=device)
            new_a.scatter_(1, unmerged, torch.arange(ma - r, device=device).expand(n, -1))
            new_a.scatter_(1, merged, (ma - r) + best.gather(1, merged))
            mapping = torch.empty(n, m, dtype=torch.long, device=device)
            mapping[:, 0::2] = new_a
            mapping[:, 1::2] = (ma - r) + torch.arange(mb, device=device)
            m2 = m - r
            summed = torch.zeros(n, m2, c, device=device).scatter_add_(
                1, mapping[..., None].expand(-1, -1, c), x * size[..., None])
            size = torch.zeros(n, m2, device=device).scatter_add_(1, mapping, size)
            x = F.normalize(summed / size[..., None], dim=-1)
            rep = torch.cat((rep[:, 0::2].gather(1, unmerged), rep[:, 1::2]), dim=1)
            assign = mapping.gather(1, assign)
        return assign, rep

    @staticmethod
    def _camera_merge_groups(features: torch.Tensor, camera: torch.Tensor, keep: int):
        """ToMe bipartite soft matching restricted to tokens of the same camera, for one sample.

        features [n,C], camera [n] -> (assign [n] in [0,keep), rep [keep] indices into n). As
        _bipartite_merge_groups (A/B alternation, every A token matched to its most similar B token, the best
        matches merged, size-weighted means), but an A token can only be matched to a B token of its own camera,
        and the n - keep merges are spread over at least two rounds; more rounds are added while a round cannot
        find enough same-camera partners.
        """
        n = features.shape[0]
        if not 0 < keep < n:
            raise ValueError(f"Camera-restricted merging needs 0 < keep < tokens, got {keep}, {n}.")
        device = features.device
        x = F.normalize(features.float(), dim=-1)
        size = torch.ones(n, device=device)
        assign = torch.arange(n, device=device)
        rep = torch.arange(n, device=device)
        cam = camera.to(device)
        remove, rounds_left = n - keep, 2
        while remove > 0:
            m = x.shape[0]
            a, b = x[0::2], x[1::2]
            ma, mb = a.shape[0], b.shape[0]
            similarity = (a @ b.T).masked_fill(cam[0::2][:, None] != cam[1::2][None, :], float("-inf"))
            value, best = similarity.max(dim=-1)                                     # [Ma]
            possible = int(torch.isfinite(value).sum().item())
            if possible == 0:
                raise RuntimeError("Camera-restricted merging found no same-camera pair to merge.")
            r = min(remove, possible, max(1, -(-remove // rounds_left)) if rounds_left > 0 else remove)
            rounds_left -= 1
            order = value.argsort(descending=True)                                   # -inf (no partner) last
            merged, unmerged = order[:r], order[r:]
            new_a = torch.empty(ma, dtype=torch.long, device=device)
            new_a[unmerged] = torch.arange(ma - r, device=device)
            new_a[merged] = (ma - r) + best[merged]
            mapping = torch.empty(m, dtype=torch.long, device=device)
            mapping[0::2] = new_a
            mapping[1::2] = (ma - r) + torch.arange(mb, device=device)
            m2 = m - r
            summed = torch.zeros(m2, x.shape[1], device=device).index_add_(0, mapping, x * size[:, None])
            size = torch.zeros(m2, device=device).index_add_(0, mapping, size)
            x = F.normalize(summed / size[:, None], dim=-1)
            rep = torch.cat((rep[0::2][unmerged], rep[1::2]))
            cam = torch.cat((cam[0::2][unmerged], cam[1::2]))
            assign = mapping[assign]
            remove -= r
        return assign, rep

    @torch.no_grad()
    def _structure_selection(self, current: torch.Tensor, occupancy: torch.Tensor, slot_present: torch.Tensor,
                             ratio: Optional[float] = None, current_share: Optional[float] = None) -> dict:
        """token_keep.score=structure: the token layout of one forward / inference call (see the comment at
        REFERENCE_FREE_KEEP_SCORES). Depends only on the clean current frame, so it is computed once per call.

        current [B,S,C,H,W] clean current Edge features (one token per patch); occupancy [B,S,P] Edge occupancy of
        the current frame; slot_present [B,S]. Returns, for a fixed number T = ratio x S x 2P of tokens per sample
        (in the reduced sequence: the current groups, then the future positions, then padding):
          seq_idx [B,T]       position in the full camera layout (slot*2P + frame*P + patch) of each token
                              (a current group: its representative member, whose RoPE position it takes)
          is_current [B,T], token_present [B,T]
          full_src [B,S*2P]   index of the token that carries each full position (a current patch: its group; a
                              future patch: its own token), -1 for none (empty current patch, future position not
                              instantiated, absent camera)
          current_valid, future_mask [B,S,P]   current patches with a token / instantiated future positions
          counts [B,3]        non-empty current patches, current tokens, future tokens
        """
        keep = self.token_keep
        ratio = self.token_keep_ratio if ratio is None else float(ratio)
        share = float(keep.get("current_share", 0.5)) if current_share is None else float(current_share)
        threshold = float(keep.get("empty_threshold", 0.003))
        ring = int(keep.get("ring", 1))
        batch_size, num_slots, channels, height, width = current.shape
        patches = height * width
        if occupancy is None or tuple(occupancy.shape) != (batch_size, num_slots, patches):
            raise ValueError(f"token_keep.score=structure needs the Edge occupancy [B,S,P] = "
                             f"{(batch_size, num_slots, patches)}, got {None if occupancy is None else tuple(occupancy.shape)}.")
        device = current.device
        per_slot = 2 * patches
        total = int(round(ratio * num_slots * per_slot))
        cap = int(share * total)
        if cap < 1 or total - cap < 1:
            raise ValueError(f"Structure budget {total} with current share {share} leaves no current or future token.")
        present = slot_present.to(device=device, dtype=torch.bool)
        occ = occupancy.to(device=device, dtype=torch.float32)
        nonempty = (occ >= threshold) & present[..., None]                          # [B,S,P]
        features = current.reshape(batch_size, num_slots, channels, patches).transpose(2, 3)
        # Future ranking: the current structure first (by its occupancy), then the ring around it (by the
        # largest occupancy within `ring` patches); absent cameras never.
        if ring > 0:
            neighbour = F.max_pool2d(occ.reshape(batch_size * num_slots, 1, height, width), 2 * ring + 1,
                                     stride=1, padding=ring).reshape(batch_size, num_slots, patches)
        else:
            neighbour = torch.zeros_like(occ)
        future_score = torch.where(nonempty, 10.0 + occ, neighbour)
        future_score = future_score.masked_fill(~present[..., None], float("-inf")).reshape(batch_size, -1)

        slot_of = torch.arange(num_slots, device=device).repeat_interleave(patches)  # flat (slot, patch) -> slot
        patch_of = torch.arange(patches, device=device).repeat(num_slots)
        seq_idx = torch.zeros(batch_size, total, dtype=torch.long, device=device)
        is_current = torch.zeros(batch_size, total, dtype=torch.bool, device=device)
        token_present = torch.zeros(batch_size, total, dtype=torch.bool, device=device)
        full_src = torch.full((batch_size, num_slots * per_slot), -1, dtype=torch.long, device=device)
        future_mask = torch.zeros(batch_size, num_slots * patches, dtype=torch.bool, device=device)
        counts = torch.zeros(batch_size, 3, dtype=torch.long)
        for b in range(batch_size):
            idx = nonempty[b].reshape(-1).nonzero().squeeze(1)                       # flat (slot, patch), sorted
            n = int(idx.numel())
            if n > cap:
                assign, rep = self._camera_merge_groups(features[b].reshape(-1, channels)[idx], slot_of[idx], cap)
                rep_flat = idx[rep]
                order = rep_flat.argsort()                                           # groups in position order
                rank = torch.empty_like(order)
                rank[order] = torch.arange(cap, device=device)
                group, rep_flat, kc = rank[assign], rep_flat[order], cap
            else:
                group, rep_flat, kc = torch.arange(n, device=device), idx, n
            seq_idx[b, :kc] = slot_of[rep_flat] * per_slot + patch_of[rep_flat]
            is_current[b, :kc] = True
            token_present[b, :kc] = True
            full_src[b, slot_of[idx] * per_slot + patch_of[idx]] = group
            kf = min(total - kc, int(torch.isfinite(future_score[b]).sum().item()))
            top = future_score[b].topk(kf).indices.sort().values
            position = slot_of[top] * per_slot + patches + patch_of[top]
            seq_idx[b, kc:kc + kf] = position
            token_present[b, kc:kc + kf] = True
            full_src[b, position] = kc + torch.arange(kf, device=device)
            future_mask[b, top] = True
            counts[b] = torch.tensor((n, kc, kf))
        return {
            "seq_idx": seq_idx, "is_current": is_current, "token_present": token_present, "full_src": full_src,
            "current_valid": nonempty, "future_mask": future_mask.reshape(batch_size, num_slots, patches),
            "counts": counts, "grid": (height, width),
        }

    @staticmethod
    def _structure_tokens(pre: dict, selection: dict) -> dict:
        """The reduced pre-transformer state of a structure selection: a current group is the mean of its members'
        tokens with the modulation, RGB-context mask and RoPE position of its representative; a future token is
        the token at its position; padding tokens are zeros and absent."""
        if "token_present" in pre or int(pre["tokens_per_slot"]) != 2 * int(pre["current_tokens_per_slot"]):
            raise ValueError("token_keep.score=structure needs one current and one future frame per camera.")
        tokens = pre["tokens"]
        batch_size, full_len, dim = tokens.shape
        seq_idx, full_src = selection["seq_idx"], selection["full_src"]
        total = seq_idx.shape[1]
        if full_src.shape[1] != full_len:
            raise ValueError(f"Structure selection covers {full_src.shape[1]} positions, the layout has {full_len}.")
        target = torch.where(full_src >= 0, full_src, total)                         # total = discarded
        summed = torch.zeros(batch_size, total + 1, dim, device=tokens.device, dtype=torch.float32).scatter_add_(
            1, target[..., None].expand(-1, -1, dim), tokens.float())
        count = torch.zeros(batch_size, total + 1, device=tokens.device).scatter_add_(
            1, target, torch.ones_like(target, dtype=torch.float32))
        reduced = (summed[:, :total] / count[:, :total, None].clamp(min=1.0)).to(tokens.dtype)

        def take(x):
            index = seq_idx.reshape(*seq_idx.shape, *([1] * (x.ndim - 2)))
            return torch.gather(x, 1, index.expand(-1, -1, *x.shape[2:]))

        selected = dict(pre)
        selected.update(
            tokens=reduced,
            t_mod=take(pre["t_mod"]),
            context_mask=take(pre["context_mask"]),
            freqs=pre["freqs"][seq_idx],                                              # per-sample RoPE [B,T,...]
            num_slots=1,
            tokens_per_slot=total,
            token_present=selection["token_present"],
            structure=selection,
        )
        return selected

    @staticmethod
    def _structure_mask(is_current: torch.Tensor, token_present: torch.Tensor, memory_tokens: int,
                        memory_present: Optional[torch.Tensor], action_len: int) -> torch.Tensor:
        """[B,1,L,L] attention mask of a structure layout [camera tokens | memory | action], with the rules of
        _build_video_action_mask per token type: current tokens see the current tokens (all cameras) and the
        memory; memory tokens only the memory; future and action tokens everything. Absent tokens see only
        themselves (as _apply_token_presence_to_mask)."""
        batch_size, total = is_current.shape
        device = is_current.device
        none = lambda n: torch.zeros(batch_size, n, dtype=torch.bool, device=device)
        every = lambda n: torch.ones(batch_size, n, dtype=torch.bool, device=device)
        current = torch.cat((is_current, none(memory_tokens + action_len)), dim=1)
        memory = torch.cat((none(total), every(memory_tokens), none(action_len)), dim=1)
        rest = ~current & ~memory
        mask = ((current[:, :, None] & (current | memory)[:, None, :])
                | (memory[:, :, None] & memory[:, None, :]) | rest[:, :, None])
        memory_on = every(memory_tokens) if memory_present is None else memory_present.to(
            device=device, dtype=torch.bool)[:, None].expand(-1, memory_tokens)
        present = torch.cat((token_present.to(device), memory_on, every(action_len)), dim=1)
        mask = mask & present[:, :, None] & present[:, None, :]
        seq_len = present.shape[1]
        eye = torch.eye(seq_len, dtype=torch.bool, device=device).expand(batch_size, -1, -1)
        mask = torch.where((~present)[:, :, None], eye, mask)
        return mask[:, None]

    @classmethod
    def _dense_merge_groups(cls, features: torch.Tensor, score: torch.Tensor, keep: int, dense: int):
        """Score-guided merging: [N,P,C], [N,P] -> (assign [N,P] in [0,keep), rep [N,keep]).

        The `dense` highest-score patches are groups of their own (ids 0..dense-1, in patch order); the other
        patches, in patch order, are ToMe-merged (_bipartite_merge_groups) into the remaining keep - dense groups.
        """
        n, p, c = features.shape
        if not 0 < dense < keep < p:
            raise ValueError(f"Score-guided merging needs 0 < dense < keep < patches, got {dense}, {keep}, {p}.")
        order = score.argsort(dim=-1, descending=True, stable=True)
        dense_idx = order[:, :dense].sort(dim=-1).values
        rest_idx = order[:, dense:].sort(dim=-1).values
        rest = features.gather(1, rest_idx[..., None].expand(-1, -1, c))
        rest_assign, rest_rep = cls._bipartite_merge_groups(rest, keep - dense)
        device = features.device
        assign = torch.empty(n, p, dtype=torch.long, device=device)
        assign.scatter_(1, dense_idx, torch.arange(dense, device=device).expand(n, -1).contiguous())
        assign.scatter_(1, rest_idx, dense + rest_assign)
        rep = torch.cat((dense_idx, rest_idx.gather(1, rest_rep)), dim=1)
        return assign, rep

    @staticmethod
    def _patch_features(pre: dict, current: torch.Tensor) -> torch.Tensor:
        """Clean current features of every patch: [B,S,C,H,W] -> [B,S,P,C] (needs patch_size [1,1,1])."""
        batch_size, num_slots, channels, height, width = current.shape
        _, grid_h, grid_w = pre["flat"]["meta"]["grid_size"]
        if (grid_h, grid_w) != (height, width):
            raise ValueError("Token merging needs one token per feature patch (patch_size [1,1,1]).")
        return current.reshape(batch_size, num_slots, channels, height * width).transpose(2, 3)

    def _merge_video_tokens(self, pre: dict, features: torch.Tensor, keep: int,
                            scores: Optional[torch.Tensor] = None, dense: int = 0) -> tuple[dict, dict]:
        """Merge each slot's per-frame tokens of `pre` into `keep` groups (see _bipartite_merge_groups).

        features: [B,S,per_frame,C] clean current features of those tokens (the grouping is computed once
        and applied to every frame). Used by token_keep.score=tome on all patches and by prune_ratio on the
        patches kept by the score. With dense > 0 (token_keep.dense_ratio), the `dense` highest-`scores`
        ([B,S,per_frame]) patches of each slot stay single tokens (see _dense_merge_groups).
        """
        per_frame = int(pre["tokens_per_frame"])
        per_slot = int(pre["tokens_per_slot"])
        if int(pre["current_tokens_per_slot"]) != per_frame or per_slot % per_frame:
            raise ValueError("token_keep requires patched current and future frames.")
        if "token_present" in pre:
            raise ValueError("Token merging works per camera slot.")
        frames = per_slot // per_frame
        batch_size, num_slots, _, channels = features.shape
        features = features.reshape(batch_size * num_slots, per_frame, channels)
        with torch.no_grad():
            if dense:
                assign, rep = self._dense_merge_groups(
                    features, scores.reshape(batch_size * num_slots, per_frame), keep, dense)
            else:
                assign, rep = self._bipartite_merge_groups(features, keep)
        device = features.device
        assign = assign.reshape(batch_size, num_slots, 1, per_frame)
        rep = rep.reshape(batch_size, num_slots, 1, keep)
        frame_offset = torch.arange(frames, device=device)[None, None, :, None]
        slot_offset = torch.arange(num_slots, device=device)[None, :, None, None]
        merge_idx = (assign + frame_offset * keep + slot_offset * frames * keep).reshape(batch_size, -1)
        rep_idx = (rep + frame_offset * per_frame + slot_offset * per_slot).reshape(batch_size, -1)
        tokens = pre["tokens"]
        dim = tokens.shape[-1]
        summed = torch.zeros(batch_size, num_slots * frames * keep, dim, device=device, dtype=torch.float32)
        summed = summed.scatter_add(1, merge_idx[..., None].expand(-1, -1, dim), tokens.float())
        count = torch.zeros(batch_size, num_slots * frames * keep, device=device).scatter_add_(
            1, merge_idx, torch.ones_like(merge_idx, dtype=torch.float32))
        merged = (summed / count[..., None]).to(tokens.dtype)

        def take(x):
            index = rep_idx.reshape(*rep_idx.shape, *([1] * (x.ndim - 2)))
            return torch.gather(x, 1, index.expand(-1, -1, *x.shape[2:]))

        selected = dict(pre)
        selected.update(
            tokens=merged,
            t_mod=take(pre["t_mod"]),
            context_mask=take(pre["context_mask"]),
            # Shared RoPE table [L,...] (all patches) or per-sample [B,L,...] (after a score-based drop).
            freqs=pre["freqs"][rep_idx] if pre["freqs"].ndim == 3 else take(pre["freqs"]),
            tokens_per_slot=frames * keep,
            tokens_per_frame=keep,
            current_tokens_per_slot=keep,
        )
        return selected, {"merge_idx": merge_idx, "full_len": num_slots * per_slot, "latent_mask": None}

    def _action_attention_pruner(self, pre: dict, slot_present: torch.Tensor, action_seq_len: int, state: dict,
                                 memory_present: Optional[torch.Tensor] = None):
        """token_keep.score=action_attention: MoT layer hook that drops video patches after `layer` layers.

        A patch is scored by the attention its current and future tokens receive from the action queries
        of the last full layer (softmax over the video keys an action query may attend to, averaged over
        heads and action queries). The same patch positions are kept in both frames, as in token_keep;
        dropped positions leave the transformer and the video loss. Content-memory tokens (pre["memory_tokens"],
        after the camera slots; memory_present [B]) take part in the softmax but are never dropped.
        """
        per_frame = int(pre["tokens_per_frame"])
        per_slot = int(pre["tokens_per_slot"])
        if int(pre["current_tokens_per_slot"]) != per_frame or per_slot % per_frame:
            raise ValueError("token_keep requires patched current and future frames.")
        frames = per_slot // per_frame
        num_slots = int(pre["num_slots"])
        keep = max(1, int(round(self.token_keep_ratio * per_frame)))
        camera_len = num_slots * per_slot
        memory_tokens = int(pre.get("memory_tokens", 0))
        if memory_tokens and memory_present is None:
            raise ValueError("action_attention pruning with memory tokens needs memory_present.")
        video_len = camera_len + memory_tokens
        layer = int(self.token_keep["layer"])
        heads = self.mot.num_heads

        def hook(layer_idx, q, k, tokens_all, freqs_all, t_mod_all, context_all, attention_mask):
            if layer_idx != layer - 1:
                return None
            batch_size = tokens_all["video"].shape[0]
            device = tokens_all["video"].device
            with torch.no_grad():
                qa = q["action"].float().reshape(batch_size, action_seq_len, heads, -1)
                kv = k["video"].float().reshape(batch_size, video_len, heads, -1)
                logits = torch.einsum("bahd,bvhd->bhav", qa, kv) / math.sqrt(qa.shape[-1])
                allowed = attention_mask[:, 0, video_len:, :video_len].to(device)
                logits = logits.masked_fill(~allowed[:, None], float("-inf"))
                prob = torch.nan_to_num(logits.softmax(dim=-1), nan=0.0)
                score = prob[..., :camera_len].mean(dim=(1, 2)).reshape(
                    batch_size, num_slots, frames, per_frame).sum(dim=2)
                patch_idx = score.topk(keep, dim=-1).indices.sort(dim=-1).values          # [B,S,K]
            token_idx = (patch_idx[:, :, None, :]
                         + (torch.arange(frames, device=device) * per_frame)[None, None, :, None])
            token_idx = (token_idx.reshape(batch_size, num_slots, frames * keep)
                         + (torch.arange(num_slots, device=device) * per_slot)[None, :, None]).reshape(batch_size, -1)
            stream_idx = token_idx                                   # kept camera tokens, then every memory token
            if memory_tokens:
                stream_idx = torch.cat((token_idx, torch.arange(camera_len, video_len, device=device).expand(
                    batch_size, -1)), dim=1)

            def take(x):
                index = stream_idx.reshape(*stream_idx.shape, *([1] * (x.ndim - 2)))
                return torch.gather(x, 1, index.expand(-1, -1, *x.shape[2:]))

            video_context = dict(context_all["video"])
            video_context["mask"] = take(video_context["mask"])
            base_mask = self._build_video_action_mask(
                num_slots=num_slots, tokens_per_slot=frames * keep, tokens_per_frame=keep,
                action_seq_len=action_seq_len, device=device, current_tokens_per_slot=keep,
                memory_tokens=memory_tokens,
            )
            present = [self._video_token_present(slot_present.to(device), frames * keep)]
            if memory_tokens:
                present.append(memory_present.to(device=device, dtype=torch.bool)[:, None].expand(-1, memory_tokens))
            present.append(torch.ones((batch_size, action_seq_len), dtype=torch.bool, device=device))
            present = torch.cat(present, dim=1)
            mask = self._apply_token_presence_to_mask(base_mask, present)
            patch_mask = torch.zeros(batch_size, num_slots, per_frame, dtype=torch.bool, device=device)
            patch_mask.scatter_(2, patch_idx, True)
            state.update(token_idx=token_idx, full_len=camera_len, patch_mask=patch_mask)
            return (
                {**tokens_all, "video": take(tokens_all["video"])},
                {**freqs_all, "video": freqs_all["video"][stream_idx]},
                {**t_mod_all, "video": take(t_mod_all["video"])},
                {**context_all, "video": video_context},
                mask,
            )

        return hook

    def _patch_keep_scores(self, pre: dict, current: torch.Tensor, external=None) -> torch.Tensor:
        """[B,S,P] per-patch token_keep scores: external, internal (random|grid) or the blank-latent distance."""
        batch_size, num_slots, _, height, width = current.shape
        _, grid_h, grid_w = pre["flat"]["meta"]["grid_size"]
        patch_h, patch_w = height // grid_h, width // grid_w
        if external is not None:
            if tuple(external.shape) != (batch_size, num_slots, grid_h * grid_w):
                raise ValueError(f"External token scores {tuple(external.shape)} do not match "
                                 f"{(batch_size, num_slots, grid_h * grid_w)}.")
            return external
        if self.token_keep.get("score") in ("random", "grid"):
            return self._internal_keep_scores(batch_size, num_slots, grid_h, grid_w)
        distance = (current.float() - self.token_keep_blank_latent[None, None]).norm(dim=2)
        return F.avg_pool2d(
            distance.reshape(batch_size * num_slots, 1, height, width), (patch_h, patch_w),
        ).reshape(batch_size, num_slots, grid_h * grid_w)

    def _select_video_tokens(self, pre: dict, current: torch.Tensor, external=None, slot_present=None,
                             ratio: Optional[float] = None) -> tuple[dict, dict]:
        """Keep the highest-score patches of every camera slot, or of all slots jointly (see token_keep)."""
        per_frame = int(pre["tokens_per_frame"])
        per_slot = int(pre["tokens_per_slot"])
        if int(pre["current_tokens_per_slot"]) != per_frame or per_slot % per_frame:
            raise ValueError("token_keep requires patched current and future frames.")
        frames = per_slot // per_frame
        batch_size, num_slots, _, height, width = current.shape
        _, grid_h, grid_w = pre["flat"]["meta"]["grid_size"]
        patch_h, patch_w = height // grid_h, width // grid_w
        score = self._patch_keep_scores(pre, current, external)
        keep = max(1, int(round((self.token_keep_ratio if ratio is None else ratio) * per_frame)))
        if self.token_keep.get("allocation") == "joint":
            return self._select_video_tokens_joint(pre, score, keep * num_slots, frames, slot_present,
                                                   (patch_h, patch_w))
        patch_idx = score.topk(keep, dim=-1).indices.sort(dim=-1).values  # [B,S,K]
        device = current.device
        token_idx = (
            patch_idx[:, :, None, :]
            + (torch.arange(frames, device=device) * per_frame)[None, None, :, None]
        ).reshape(batch_size, num_slots, frames * keep)
        token_idx = (token_idx + (torch.arange(num_slots, device=device) * per_slot)[None, :, None])
        token_idx = token_idx.reshape(batch_size, num_slots * frames * keep)

        def take(x):
            index = token_idx.reshape(*token_idx.shape, *([1] * (x.ndim - 2)))
            return torch.gather(x, 1, index.expand(-1, -1, *x.shape[2:]))

        selected = dict(pre)
        selected.update(
            tokens=take(pre["tokens"]),
            t_mod=take(pre["t_mod"]),
            context_mask=take(pre["context_mask"]),
            freqs=pre["freqs"][token_idx],
            tokens_per_slot=frames * keep,
            tokens_per_frame=keep,
            current_tokens_per_slot=keep,
        )
        patch_mask = torch.zeros(batch_size, num_slots, grid_h * grid_w, dtype=torch.bool, device=device)
        patch_mask.scatter_(2, patch_idx, True)
        latent_mask = patch_mask.reshape(batch_size, num_slots, grid_h, grid_w)
        latent_mask = latent_mask.repeat_interleave(patch_h, 2).repeat_interleave(patch_w, 3)
        return selected, {"token_idx": token_idx, "full_len": num_slots * per_slot, "latent_mask": latent_mask,
                          "patch_idx": patch_idx}

    def _select_video_tokens_joint(self, pre: dict, score: torch.Tensor, keep: int, frames: int,
                                   slot_present, patch_size) -> tuple[dict, dict]:
        """token_keep.allocation=joint: one top-`keep` over the patches of all cameras.

        The kept tokens form one group, [current tokens of all cameras | future tokens], so the attention
        mask is that of a single slot (current tokens attend to the current tokens of every camera anyway);
        each token keeps its own camera's RoPE offset, RGB-context mask and presence.
        """
        batch_size, num_slots, patches = score.shape
        per_frame, per_slot = int(pre["tokens_per_frame"]), int(pre["tokens_per_slot"])
        device = score.device
        if slot_present is not None:          # never spend the budget on a missing camera
            score = score.masked_fill(~slot_present.to(device=device, dtype=torch.bool)[..., None], float("-inf"))
        flat_idx = score.reshape(batch_size, num_slots * patches).topk(keep, dim=-1).indices.sort(dim=-1).values
        slot, patch = flat_idx // patches, flat_idx % patches                       # [B,K]
        frame_offset = (torch.arange(frames, device=device) * per_frame)[None, :, None]
        token_idx = (slot[:, None] * per_slot + frame_offset + patch[:, None]).reshape(batch_size, frames * keep)

        def take(x):
            index = token_idx.reshape(*token_idx.shape, *([1] * (x.ndim - 2)))
            return torch.gather(x, 1, index.expand(-1, -1, *x.shape[2:]))

        present = (torch.ones(batch_size, num_slots, dtype=torch.bool, device=device) if slot_present is None
                   else slot_present.to(device=device, dtype=torch.bool))
        selected = dict(pre)
        selected.update(
            tokens=take(pre["tokens"]),
            t_mod=take(pre["t_mod"]),
            context_mask=take(pre["context_mask"]),
            freqs=pre["freqs"][token_idx],
            num_slots=1,
            tokens_per_slot=frames * keep,
            tokens_per_frame=keep,
            current_tokens_per_slot=keep,
            token_present=present.gather(1, slot).repeat(1, frames),
        )
        patch_mask = torch.zeros(batch_size, num_slots * patches, dtype=torch.bool, device=device)
        patch_mask.scatter_(1, flat_idx, True)
        _, grid_h, grid_w = pre["flat"]["meta"]["grid_size"]
        latent_mask = patch_mask.reshape(batch_size, num_slots, grid_h, grid_w)
        latent_mask = latent_mask.repeat_interleave(patch_size[0], 2).repeat_interleave(patch_size[1], 3)
        return selected, {"token_idx": token_idx, "full_len": num_slots * per_slot, "latent_mask": latent_mask}

    def _rgb_slots(self, mv, main, wrist):
        if not self.explicit_geometry:
            return mv["z_t_slots"]
        if main is None or wrist is None:
            raise ValueError("Explicit geometry requires separate current RGB latents.")
        rgb = torch.cat((main, wrist), dim=1)
        channels = 16
        if self.edge_dino:
            # [B,S,N,D] RGB patch tokens -> [B,S,D,1,H,W], the layout of the Edge tokens.
            channels, (height, width) = mv["z_t_slots"].shape[2], mv["z_t_slots"].shape[-2:]
            if rgb.ndim != 4 or tuple(rgb.shape[2:]) != (height * width, channels):
                raise ValueError(f"Invalid current RGB DINOv3 shape: {tuple(rgb.shape)}")
            rgb = rgb.reshape(*rgb.shape[:2], height, width, channels).permute(0, 1, 4, 2, 3).unsqueeze(3)
        expected = (*mv["z_t_slots"].shape[:2], channels, 1, *mv["z_t_slots"].shape[-2:])
        if tuple(rgb.shape) != expected:
            raise ValueError(f"Invalid current RGB shape: {rgb.shape}, expected {expected}")
        return rgb

    def _binding_state(self, mv: dict, z_rgb_main, z_rgb_wrist, train: bool) -> dict:
        """Per-call state of the appearance binding: the current RGB features [B,S,P,C] and, in training, the
        sampled masks (models/binding.py, part 2)."""
        if z_rgb_main is None or z_rgb_wrist is None:
            raise ValueError("Appearance binding requires the current RGB features (z_rgb_main / z_rgb_wrist).")
        rgb = torch.cat((z_rgb_main, z_rgb_wrist), dim=1).to(self.device)
        slots = mv["z_t_slots"]
        expected = (*slots.shape[:2], slots.shape[-2] * slots.shape[-1], slots.shape[2])
        if tuple(rgb.shape) != expected:
            raise ValueError(f"Invalid current RGB DINOv3 shape {tuple(rgb.shape)}, expected {expected}.")
        state = {"rgb": rgb, "edge_mask": None, "rgb_keep": None}
        if train:
            state["edge_mask"], state["rgb_keep"] = self.binding.sample_masks(*rgb.shape[:3], rgb.device)
        return state

    def _bind_appearance(self, pre: dict, binding: dict) -> tuple[dict, dict]:
        """Apply the binding to the pre-transformer state: mask current Edge tokens (training) and return the
        per-layer RGB injection of the current-frame tokens as MoT.forward(inject_all=...)."""
        num_slots, per_slot = int(pre["num_slots"]), int(pre["tokens_per_slot"])
        current = int(pre["current_tokens_per_slot"])
        if per_slot != 2 * current:
            raise ValueError("Appearance binding expects one clean current frame and one future frame per camera, "
                             f"got {per_slot} tokens per camera with {current} current tokens.")
        tokens = pre["tokens"]
        index = (torch.arange(num_slots, device=tokens.device)[:, None] * per_slot
                 + torch.arange(current, device=tokens.device)[None]).flatten()
        if binding.get("edge_mask") is not None:
            tokens = tokens.index_copy(1, index, self.binding.mask_edges(tokens[:, index], binding["edge_mask"]))
        values = binding.get("values")
        if values is None:
            values = self.binding.injections(binding["rgb"], binding.get("rgb_keep"))
            if not self.training:
                binding["values"] = values          # fixed over the denoising steps of one inference call
        return {**pre, "tokens": tokens}, {"video": (index, values)}

    def _memory_state(self, mv: dict, z_mem_main, memory_present=None, z_mem_edge_main=None) -> dict:
        """Per-call state of the content memory: RGB features [B,P,C] of the memory frame of the head camera and
        which samples have one (memory_present [B] bool; absent = the memory tokens are masked out). With
        memory.edge also the edge features [B,P,C] of the memory frame (z_mem_edge_main)."""
        if z_mem_main is None:
            raise ValueError("The content memory requires the RGB features of the memory frame (z_mem_main).")
        slots = mv["z_t_slots"]
        if int(mv["num_main_slots"]) != 1:
            raise ValueError("The content memory supports one main (head) camera slot.")
        expected = (slots.shape[0], 1, slots.shape[-2] * slots.shape[-1], slots.shape[2])
        if tuple(z_mem_main.shape) != expected:
            raise ValueError(f"Invalid memory RGB DINOv3 shape {tuple(z_mem_main.shape)}, expected {expected}.")
        present = mv["slot_present"][:, 0].to(self.device)
        if memory_present is not None:
            present = present & memory_present.to(device=self.device, dtype=torch.bool)
        state = {"rgb": z_mem_main[:, 0].to(self.device), "present": present}
        if self.memory.edge:
            if z_mem_edge_main is None or tuple(z_mem_edge_main.shape) != expected:
                raise ValueError("memory.edge requires the edge features of the memory frame (z_mem_edge_main), "
                                 f"shaped {expected}.")
            state["edge"] = z_mem_edge_main[:, 0].to(self.device)
        return state

    def _memory_read_hook(self, memory: dict, patches: int, out: dict, structure: Optional[dict] = None):
        """MoT layer hook of the in-trunk memory read (memory.read, models/memory.py part 5). The video tokens are
        [camera slots | memory]; the head camera is slot 0 and its current frame the first `patches` tokens. After
        block `read_layer` these tokens add what they read from the memory; the attention goes to out["attention"]
        for the recall loss. Only step-invariant tokens are read and changed.

        With token_keep.score=structure (MiniWAM_readsparse, 2026-12-16) the camera tokens are a per-sample reduced
        layout [current groups | future | padding]. A head-camera current patch is carried by its group token
        (structure["full_src"][:, :patches]; -1 = empty patch, no token). The read stays per patch, [B,P,P], so the
        recall loss supervises it exactly as without reduction: a patch reads with the state of its group, a group
        token adds the mean of its members' reads (the members share the query, so this is the group's own read),
        and empty patches read nothing (they are excluded from the recall loss by patch_valid). With every patch
        kept this is the unreduced read."""
        layer = self.memory.read_layer
        source = None if structure is None else structure["full_src"][:, :patches]      # [B,P] token of each patch

        def hook(layer_idx, q, k, tokens_all, freqs_all, t_mod_all, context_all, attention_mask):
            if layer_idx + 1 != layer:
                return None
            video = tokens_all["video"]
            if source is None:
                attention, update = self.memory.trunk_read(
                    video[:, :patches], video[:, -patches:], memory["rgb"], memory["present"])
                video = torch.cat((video[:, :patches] + update.to(video.dtype), video[:, patches:]), dim=1)
            else:
                camera = video.shape[1] - patches                                       # reduced camera tokens
                dim = video.shape[-1]
                index = source.to(video.device)
                valid = index >= 0
                query = video[:, :camera].gather(1, index.clamp(min=0)[..., None].expand(-1, -1, dim))
                attention, update = self.memory.trunk_read(
                    query, video[:, -patches:], memory["rgb"], memory["present"])
                update = update * valid[..., None].to(update.dtype)
                target = torch.where(valid, index, torch.full_like(index, camera))      # camera = discarded
                summed = update.new_zeros(update.shape[0], camera + 1, dim).scatter_add(
                    1, target[..., None].expand(-1, -1, dim), update)
                count = update.new_zeros(update.shape[0], camera + 1).scatter_add(
                    1, target, valid.to(update.dtype))
                delta = summed[:, :camera] / count[:, :camera, None].clamp(min=1.0)
                video = torch.cat((video[:, :camera] + delta.to(video.dtype), video[:, camera:]), dim=1)
            out["attention"] = attention
            return {**tokens_all, "video": video}, freqs_all, t_mod_all, context_all, attention_mask

        return hook

    def _append_memory(self, pre: dict, memory: dict, full: Optional[dict] = None) -> dict:
        """Append the memory tokens to the pre-transformer video state (after the camera slots).

        They are a clean frame of the head camera: its patch positions at time index memory.time_index, the
        modulation and the text-context mask of the head camera's clean current tokens. `pre` may be a reduced
        camera layout (token_keep tome); `full` is then the unreduced one, which fixes the memory's patch count
        (all patches: the memory frame is never reduced)."""
        full = pre if full is None else full
        per_slot, current = int(full["tokens_per_slot"]), int(full["current_tokens_per_slot"])
        if per_slot != 2 * current:
            raise ValueError("The content memory expects one clean current frame and one future frame per camera, "
                             f"got {per_slot} tokens per camera with {current} current tokens.")
        tokens = memory.get("tokens")
        if tokens is None:
            tokens = self.memory.tokens(memory["rgb"], pre["tokens"].dtype, memory.get("edge"))
            if not self.training:
                memory["tokens"] = tokens           # fixed over the denoising steps of one inference call
        if tokens.shape[1] != current:
            raise ValueError(f"The memory frame has {tokens.shape[1]} patches, the camera frames have {current}.")
        _, grid_h, grid_w = full["flat"]["meta"]["grid_size"]
        freqs = self.video_dit._build_3d_rope_freqs(
            (1, grid_h, grid_w), tokens.device,
            w_offset=int(full["slot_ids"][0]) * self.camera_rope_slot_stride, t_offset=self.memory.time_index,
        )
        if pre["freqs"].ndim == freqs.ndim:
            freqs = torch.cat((pre["freqs"], freqs), dim=0)                     # shared RoPE table [L,...]
        else:                                                                    # per-sample [B,L,...] after a merge
            freqs = torch.cat((pre["freqs"], freqs[None].expand(pre["freqs"].shape[0], *freqs.shape)), dim=1)
        return {
            **pre,
            "tokens": torch.cat((pre["tokens"], tokens), dim=1),
            "freqs": freqs,
            "t_mod": torch.cat((pre["t_mod"], full["t_mod"][:, :current]), dim=1),
            "context_mask": torch.cat((pre["context_mask"], full["context_mask"][:, :current]), dim=1),
            "memory_tokens": current,
        }

    def _predict_video_action(
        self,
        z_video: torch.Tensor,
        actions: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        text_ctx: torch.Tensor,
        ctx_mask: torch.Tensor,
        slot_present: torch.Tensor,
        slot_ids: tuple[int, ...],
        return_keep: bool = False,
        token_scores: Optional[torch.Tensor] = None,
        multiscale_selection=None,
        mot_cache: Optional[dict] = None,
        binding: Optional[dict] = None,
        memory: Optional[dict] = None,
        structure: Optional[dict] = None,
    ):
        transformer_video = z_video[:, :, :, 1:] if self.rgb_context is not None and not self.explicit_geometry else z_video
        full_pre = self._pre_video_slots(
            transformer_video, timestep_video, text_ctx, ctx_mask, slot_ids,
        )
        inject_all = None
        if binding is not None:
            full_pre, inject_all = self._bind_appearance(full_pre, binding)
        video_pre, keep = full_pre, None
        keep_score = self.token_keep.get("score")
        dense_ratio = self.token_keep.get("dense_ratio")
        if (keep_score == "structure") != (structure is not None):
            raise ValueError("token_keep.score=structure needs its selection (_structure_selection), and only it.")
        if structure is not None:
            video_pre = self._structure_tokens(full_pre, structure)
        elif self.token_keep_ratio is not None and (keep_score == "tome" or dense_ratio is not None):
            per_frame = int(full_pre["tokens_per_frame"])
            keep_count = max(1, int(round(self.token_keep_ratio * per_frame)))
            scores, dense = None, 0
            if dense_ratio is not None:
                # Score-guided merging: the highest-score patches stay single tokens, ToMe merges the rest.
                scores = self._patch_keep_scores(full_pre, z_video[:, :, :, 0], token_scores)
                dense = max(1, int(round(dense_ratio * per_frame)))
            video_pre, keep = self._merge_video_tokens(
                full_pre, self._patch_features(full_pre, z_video[:, :, :, 0]), keep_count, scores, dense)
        elif self.token_keep_ratio is not None and keep_score != "action_attention":
            prune_ratio = self.token_keep.get("prune_ratio")
            video_pre, keep = self._select_video_tokens(full_pre, z_video[:, :, :, 0], token_scores,
                                                        slot_present, ratio=prune_ratio)
            if prune_ratio is not None:
                # Drop by the score, then merge the kept patches of each camera down to `ratio`.
                kept = keep.pop("patch_idx")                                              # [B,S,K]
                features = self._patch_features(full_pre, z_video[:, :, :, 0])
                features = features.gather(2, kept[..., None].expand(-1, -1, -1, features.shape[-1]))
                keep_count = max(1, int(round(self.token_keep_ratio * int(full_pre["tokens_per_frame"]))))
                video_pre, merged = self._merge_video_tokens(video_pre, features, keep_count)
                keep["merge_idx"] = merged["merge_idx"]
            else:
                keep.pop("patch_idx", None)
        if self.multiscale is not None:
            if multiscale_selection is None:
                multiscale_selection = self._multiscale_selection(z_video[:, :, :, 0], z_video.shape[1])
            cells, valid = multiscale_selection[:2]
            video_pre = self.multiscale.build(
                full_pre, transformer_video, cells, valid, slot_present.to(self.device),
                self.camera_rope_slot_stride,
            )
        if memory is not None:
            # After any camera-token reduction: the memory frame keeps all its patches.
            video_pre = self._append_memory(video_pre, memory, full_pre)
        action_pre = self.action_dit.pre_dit(actions, timestep_action, text_ctx, ctx_mask)
        if structure is not None:
            # Per-sample token types (the current / future split differs between samples).
            mask = self._structure_mask(
                structure["is_current"], structure["token_present"], int(video_pre.get("memory_tokens", 0)),
                None if memory is None else memory["present"], action_pre["meta"]["seq_len"])
        else:
            base_mask = self._build_video_action_mask(
                num_slots=video_pre["num_slots"],
                tokens_per_slot=video_pre["tokens_per_slot"],
                tokens_per_frame=video_pre["tokens_per_frame"],
                action_seq_len=action_pre["meta"]["seq_len"],
                device=self.device,
                current_tokens_per_slot=video_pre["current_tokens_per_slot"],
                memory_tokens=int(video_pre.get("memory_tokens", 0)),
            )
            video_present = video_pre.get("token_present")
            if video_present is None:
                video_present = self._video_token_present(slot_present, video_pre["tokens_per_slot"])
            if memory is not None:
                video_present = torch.cat(
                    (video_present, memory["present"][:, None].expand(-1, int(video_pre["memory_tokens"]))), dim=1)
            action_present = torch.ones(
                (actions.shape[0], action_pre["meta"]["seq_len"]),
                dtype=torch.bool,
                device=self.device,
            )
            mask = self._apply_token_presence_to_mask(
                base_mask, torch.cat([video_present, action_present], dim=1),
            )
        hook, pruned = None, {}
        if self.token_keep_ratio is not None and keep_score == "action_attention":
            hook = self._action_attention_pruner(video_pre, slot_present, action_pre["meta"]["seq_len"], pruned,
                                                 None if memory is None else memory["present"])
        read_hook, read_out = None, {}
        if memory is not None and self.memory.read_layer is not None:
            if hook is not None or inject_all is not None or mot_cache is not None:
                raise ValueError("memory.read cannot be combined with in-network pruning, appearance binding or "
                                 "MINIWAM_INFER_CACHE.")
            if keep is not None or self.multiscale is not None:
                raise ValueError("memory.read supports the unreduced camera layout and token_keep.score=structure "
                                 "only (other reductions move the head camera's current tokens).")
            read_args = (memory, int(video_pre["memory_tokens"]), read_out)
            read_hook = (self._memory_read_hook(*read_args) if structure is None
                         else self._memory_read_hook(*read_args, structure))
        out = self._run_video_action_mot(video_pre, action_pre, mask, layer_hook=hook or read_hook,
                                         mot_cache=mot_cache, inject_all=inject_all)
        video_tokens = out["video"]
        if memory is not None and self.memory.read_layer is not None:
            if "attention" not in read_out:
                raise RuntimeError("memory.read: the MoT layer hook never ran.")
            memory["read_attention"] = read_out["attention"]
        memory_hidden = None
        if memory is not None:
            # The memory tokens are the last ones (also after in-network pruning) and have no output of their own.
            patches = int(video_pre["memory_tokens"])
            memory_hidden = video_tokens[:, -patches:]
            video_tokens = video_tokens[:, :-patches]
        if binding is not None:
            # Final states of the current / future tokens, [B,S,P,D] each, for the appearance-conservation loss.
            index = inject_all["video"][0]
            shape = (video_tokens.shape[0], int(full_pre["num_slots"]), int(full_pre["current_tokens_per_slot"]), -1)
            binding["hidden"] = (video_tokens[:, index].reshape(shape),
                                 video_tokens[:, index + shape[2]].reshape(shape))
        if hook is not None:
            if not pruned:
                raise RuntimeError("token_keep.score=action_attention: the MoT layer hook never ran.")
            _, grid_h, grid_w = full_pre["flat"]["meta"]["grid_size"]
            height, width = z_video.shape[-2:]
            latent_mask = pruned["patch_mask"].reshape(*pruned["patch_mask"].shape[:2], grid_h, grid_w)
            latent_mask = latent_mask.repeat_interleave(height // grid_h, 2).repeat_interleave(width // grid_w, 3)
            keep = {"token_idx": pruned["token_idx"], "full_len": pruned["full_len"], "latent_mask": latent_mask}
        if keep is not None and "merge_idx" in keep:
            # Unmerge: every member of a group receives its group's output (all its positions are supervised).
            video_tokens = video_tokens.gather(1, keep["merge_idx"][..., None].expand(-1, -1, video_tokens.shape[-1]))
        if keep is not None and "token_idx" in keep:
            # Dropped positions are decoded from zeros and never enter the loss.
            full = video_tokens.new_zeros(video_tokens.shape[0], keep["full_len"], video_tokens.shape[-1])
            video_tokens = full.scatter(
                1, keep["token_idx"][..., None].expand(-1, -1, video_tokens.shape[-1]), video_tokens,
            )
        if structure is not None:
            # Back to the full layout: current patches receive their group's output, instantiated future positions
            # their own; empty current patches and future positions without a token are decoded from zeros.
            source = structure["full_src"]
            video_tokens = video_tokens.gather(1, source.clamp(min=0)[..., None].expand(-1, -1, video_tokens.shape[-1]))
            video_tokens = video_tokens * (source >= 0)[..., None].to(video_tokens.dtype)
            height, width = z_video.shape[-2:]
            grid_h, grid_w = structure["grid"]
            keep = {"latent_mask": structure["future_mask"].reshape(-1, structure["future_mask"].shape[1], grid_h, grid_w)
                    .repeat_interleave(height // grid_h, 2).repeat_interleave(width // grid_w, 3)}
        if memory is not None:
            # Final states [B,P,D] of the head camera's current / future tokens (per patch, in the full layout:
            # merged groups are copied back to their members) and of the memory tokens, for the recall and carry
            # losses (and the diagnostics). patch_valid [B,P]: head-camera patches with an output of their own
            # (None = all; action_attention drops half of them after `layer` layers). carry_valid: the same for the
            # future tokens when it differs (structure: the instantiated future positions).
            patches = int(full_pre["current_tokens_per_slot"])
            memory["hidden"] = (video_tokens[:, :patches], video_tokens[:, patches:2 * patches], memory_hidden)
            memory["patch_valid"] = pruned["patch_mask"][:, 0] if hook is not None else None
            memory["carry_valid"] = None
            if structure is not None:
                memory["patch_valid"] = structure["current_valid"][:, 0]
                memory["carry_valid"] = structure["future_mask"][:, 0]
        if self.multiscale is not None:
            pred_video = self.multiscale.reconstruct(video_tokens, self.video_dit.head, video_pre["multiscale"])
        else:
            pred_video = self._post_video_slots(video_tokens, full_pre)
        if self.rgb_context is not None and not self.explicit_geometry:
            # Retain the existing latent/loss API; the current-frame slot has no prediction loss.
            pred_video = torch.cat((torch.zeros_like(z_video[:, :, :, :1]), pred_video), dim=3)
        pred_action = self.action_dit.post_dit(out["action"], action_pre)
        if return_keep:
            return pred_video, pred_action, None if keep is None else keep["latent_mask"]
        return pred_video, pred_action

    def training_loss(
        self,
        actions: torch.Tensor,
        text_embeds: torch.Tensor,
        text_mask: torch.Tensor,
        proprio: Optional[torch.Tensor] = None,
        action_is_pad: Optional[torch.Tensor] = None,
        z_t_main: Optional[torch.Tensor] = None,
        z_fwd_main: Optional[torch.Tensor] = None,
        main_present: Optional[torch.Tensor] = None,
        z_t_wrist: Optional[torch.Tensor] = None,
        z_fwd_wrist: Optional[torch.Tensor] = None,
        wrist_present: Optional[torch.Tensor] = None,
        z_rgb_main: Optional[torch.Tensor] = None,
        z_rgb_wrist: Optional[torch.Tensor] = None,
        token_score_main: Optional[torch.Tensor] = None,
        token_score_wrist: Optional[torch.Tensor] = None,
        z_rgb_fwd_main: Optional[torch.Tensor] = None,
        z_rgb_fwd_wrist: Optional[torch.Tensor] = None,
        z_mem_main: Optional[torch.Tensor] = None,
        memory_age: Optional[torch.Tensor] = None,
        z_mem_edge_main: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        if actions is None or text_embeds is None or text_mask is None:
            raise ValueError("`actions`, `text_embeds`, and `text_mask` are required.")
        missing = [
            name for name, value in {
                "z_t_main": z_t_main,
                "z_fwd_main": z_fwd_main,
                "main_present": main_present,
                "z_t_wrist": z_t_wrist,
                "z_fwd_wrist": z_fwd_wrist,
                "wrist_present": wrist_present,
            }.items()
            if value is None
        ]
        if missing:
            raise ValueError(f"Direct-feature MiniWAM is multiview-only; missing tensors: {missing}")
        mv = self._compose_slots(
            z_t_main, z_fwd_main, main_present, z_t_wrist, z_fwd_wrist, wrist_present,
        )
        z_video = mv["z_video"]
        slot_present = mv["slot_present"].to(device=self.device)
        slot_ids = mv["slot_ids"]
        batch_size = z_video.shape[0]
        text_ctx, ctx_mask = self.context_encoder.encode_context(
            text_embeds, text_mask, proprio,
        )
        if self.rgb_context is not None:
            text_ctx, ctx_mask = self.rgb_context(
                self._rgb_slots(mv, z_rgb_main, z_rgb_wrist), mv["slot_ids"], mv["slot_present"], text_ctx, ctx_mask,
            )

        noise_video = torch.randn_like(z_video)
        timestep_video = self.video_scheduler.sample_training_t(
            batch_size=batch_size, device=self.device, dtype=z_video.dtype,
        )
        noisy_video = self.video_scheduler.add_noise(z_video, noise_video, timestep_video)
        noisy_video[:, :, :, 0:1] = z_video[:, :, :, 0:1]
        target_video = self.video_scheduler.training_target(z_video, noise_video, timestep_video)

        noise_action = torch.randn_like(actions)
        timestep_action = self.action_scheduler.sample_training_t(
            batch_size=batch_size, device=self.device, dtype=actions.dtype,
        )
        noisy_action = self.action_scheduler.add_noise(actions, noise_action, timestep_action)
        target_action = self.action_scheduler.training_target(actions, noise_action, timestep_action)
        if not self.independent_timesteps:
            timestep_video = timestep_action.to(dtype=z_video.dtype)
            noisy_video = self.video_scheduler.add_noise(z_video, noise_video, timestep_video)
            noisy_video[:, :, :, 0:1] = z_video[:, :, :, 0:1]
            target_video = self.video_scheduler.training_target(z_video, noise_video, timestep_video)

        selection, change_label = None, None
        if self.multiscale is not None:
            change_label = self._token_scores(token_score_main, token_score_wrist)
            selection = self._multiscale_selection(z_video[:, :, :, 0], mv["num_main_slots"], change_label)
        binding = None
        if self.binding is not None:
            binding = self._binding_state(mv, z_rgb_main, z_rgb_wrist, train=self.training)
        memory = None
        if self.memory is not None:
            memory = self._memory_state(mv, z_mem_main, z_mem_edge_main=z_mem_edge_main)
        token_scores = None if self.multiscale is not None else self._token_scores(token_score_main, token_score_wrist)
        structure = None
        if self.token_keep.get("score") == "structure":
            structure = self._structure_selection(z_video[:, :, :, 0], token_scores, slot_present)
            token_scores = None
        pred_video, pred_action, keep_mask = self._predict_video_action(
            z_video=noisy_video,
            actions=noisy_action,
            timestep_video=timestep_video,
            timestep_action=timestep_action,
            text_ctx=text_ctx,
            ctx_mask=ctx_mask,
            slot_present=slot_present,
            slot_ids=slot_ids,
            return_keep=True,
            token_scores=token_scores,
            multiscale_selection=selection,
            binding=binding,
            memory=memory,
            structure=structure,
        )
        loss_video = self._compute_video_loss(
            pred_video, target_video, timestep_video, slot_present, keep_mask, pooled=structure is not None,
        )
        loss_action = self._compute_action_loss(
            pred_action, target_action, timestep_action, action_is_pad,
        )
        loss_total = self.lambda_video * loss_video + self.lambda_action * loss_action
        self._global_step += 1
        metrics = {}
        if structure is not None:
            counts = structure["counts"].float().mean(dim=0).tolist()
            metrics.update(structure_nonempty=counts[0], structure_current=counts[1], structure_future=counts[2],
                           structure_merged=counts[0] - counts[1])
        if binding is not None:
            if binding["edge_mask"] is not None:
                metrics.update(edge_masked=float(binding["edge_mask"].float().mean().item()),
                               rgb_kept=float(binding["rgb_keep"].float().mean().item()))
            if self.binding.transport_weight > 0:
                if z_rgb_fwd_main is None or z_rgb_fwd_wrist is None:
                    raise ValueError("binding.transport needs the RGB features of the future frame "
                                     "(z_rgb_fwd_main / z_rgb_fwd_wrist).")
                rgb_future = torch.cat((z_rgb_fwd_main, z_rgb_fwd_wrist), dim=1).to(self.device)
                if rgb_future.shape != binding["rgb"].shape:
                    raise ValueError(f"Future RGB features {tuple(rgb_future.shape)} do not match the current ones "
                                     f"{tuple(binding['rgb'].shape)}.")
                sigma = timestep_video.float() / float(self.video_scheduler.num_train_timesteps)
                loss_transport, transport_metrics = self.binding.transport_loss(
                    *binding["hidden"], binding["rgb"], rgb_future, slot_present, sigma)
                loss_total = loss_total + self.binding.transport_weight * loss_transport
                metrics.update(loss_transport=float(loss_transport.detach().item()), **transport_metrics)
        if memory is not None:
            if memory_age is not None:
                metrics.update(memory_age=float(memory_age.float().mean().item()))
            if self.memory.recall_weight > 0 or self.memory.carry_weight > 0:
                if z_rgb_main is None or z_rgb_fwd_main is None:
                    raise ValueError("memory.recall / memory.carry need the RGB features of the current and the "
                                     "future frame of the head camera as targets (z_rgb_main, z_rgb_fwd_main).")
                targets = (z_rgb_main[:, 0].to(self.device), z_rgb_fwd_main[:, 0].to(self.device))
                if any(target.shape != memory["rgb"].shape for target in targets):
                    raise ValueError(f"RGB targets {[tuple(t.shape) for t in targets]} do not match the memory "
                                     f"features {tuple(memory['rgb'].shape)}.")
                sigma = timestep_video.float() / float(self.video_scheduler.num_train_timesteps)
                loss_memory, memory_metrics = self.memory.losses(
                    *memory["hidden"], memory["rgb"], *targets, memory["present"], sigma,
                    recall_attention=memory.get("read_attention"),
                    patch_valid=memory.get("patch_valid"), carry_valid=memory.get("carry_valid"))
                loss_total = loss_total + loss_memory
                metrics.update(memory_metrics)
        if selection is not None and selection[2] is not None:
            loss_score, cover = self._change_score_loss(selection[2], change_label, mv["num_main_slots"], slot_present)
            loss_total = loss_total + self.multiscale.score_loss_weight * loss_score
            metrics.update(loss_score=float(loss_score.detach().item()), score_cover6=float(cover.item()))
        if self.explicit_geometry.get("modalities") == "edge_depth":
            for i, name in enumerate(("edge", "depth")):
                part = self._compute_video_loss(pred_video[:, :, i*16:(i+1)*16],
                    target_video[:, :, i*16:(i+1)*16], timestep_video, slot_present)
                metrics[f"loss_{name}"] = float(part.detach().item())
        return loss_total, {
            **metrics,
            "loss_video": float(loss_video.detach().item()),
            "loss_action": float(loss_action.detach().item()),
            "loss_total": float(loss_total.detach().item()),
        }

    @torch.no_grad()
    def infer(
        self,
        z_t_main: torch.Tensor,
        main_present: torch.Tensor,
        z_t_wrist: torch.Tensor,
        wrist_present: torch.Tensor,
        text_embeds: torch.Tensor,
        text_mask: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        num_inference_steps: int = 20,
        seed: Optional[int] = None,
        return_video: bool = False,
        z_rgb_main: Optional[torch.Tensor] = None,
        z_rgb_wrist: Optional[torch.Tensor] = None,
        token_score_main: Optional[torch.Tensor] = None,
        token_score_wrist: Optional[torch.Tensor] = None,
        z_mem_main: Optional[torch.Tensor] = None,
        memory_present: Optional[torch.Tensor] = None,
        z_mem_edge_main: Optional[torch.Tensor] = None,
    ):
        self.eval()
        token_scores = None if self.multiscale is not None else self._token_scores(token_score_main, token_score_wrist)
        if any(x is None for x in (z_t_main, main_present, z_t_wrist, wrist_present)):
            raise ValueError("Direct-feature inference requires multiview z_t/present tensors.")
        batch_size = z_t_main.shape[0]
        if self.default_num_future_frames is None:
            raise ValueError(
                "Direct-feature inference requires the native future feature horizon "
                "derived from data.future_rgb_horizon by the shared runtime protocol."
            )
        num_future = int(self.default_num_future_frames)
        if self.visual_encoder_type == "dinov3":
            z_fwd_main = torch.zeros(
                (*z_t_main.shape[:2], num_future, *z_t_main.shape[2:]),
                device=z_t_main.device,
                dtype=z_t_main.dtype,
            )
            z_fwd_wrist = torch.zeros(
                (*z_t_wrist.shape[:2], num_future, *z_t_wrist.shape[2:]),
                device=z_t_wrist.device,
                dtype=z_t_wrist.dtype,
            )
        else:
            z_fwd_main = torch.zeros(
                (*z_t_main.shape[:3], num_future, *z_t_main.shape[4:]),
                device=z_t_main.device,
                dtype=z_t_main.dtype,
            )
            z_fwd_wrist = torch.zeros(
                (*z_t_wrist.shape[:3], num_future, *z_t_wrist.shape[4:]),
                device=z_t_wrist.device,
                dtype=z_t_wrist.dtype,
            )
        mv = self._compose_slots(
            z_t_main, z_fwd_main, main_present, z_t_wrist, z_fwd_wrist, wrist_present,
        )
        z_t_slots = mv["z_t_slots"]
        slot_present = mv["slot_present"].to(device=self.device)
        slot_ids = mv["slot_ids"]
        num_main = mv["num_main_slots"]
        num_wrist = mv["num_wrist_slots"]
        _, num_slots, channels, _, height, width = z_t_slots.shape
        text_ctx, ctx_mask = self.context_encoder.encode_context(
            text_embeds, text_mask, proprio,
        )
        if self.rgb_context is not None:
            text_ctx, ctx_mask = self.rgb_context(
                self._rgb_slots(mv, z_rgb_main, z_rgb_wrist), mv["slot_ids"], mv["slot_present"], text_ctx, ctx_mask,
            )

        binding = None
        if self.binding is not None:
            binding = self._binding_state(mv, z_rgb_main, z_rgb_wrist, train=False)
        memory = None
        if self.memory is not None:
            memory = self._memory_state(mv, z_mem_main, memory_present, z_mem_edge_main)

        gen = None if seed is None else torch.Generator(device="cpu").manual_seed(seed)
        if self.token_keep.get("score") == "random":
            # One random subset per call, kept for every denoising step (drawn before the noise so the
            # initial latents of the other scores are unchanged).
            patch = self.video_dit.patch_size
            token_scores = self._internal_keep_scores(
                batch_size, num_slots, height // patch[1], width // patch[2], generator=gen)
        latents_action = torch.randn(
            (batch_size, action_horizon, self.action_dit.action_dim),
            generator=gen,
            device="cpu",
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.dtype)
        latents_video = torch.randn(
            (batch_size, num_slots, channels, 1 + num_future, height, width),
            generator=gen,
            device="cpu",
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.dtype)
        latents_video[:, :, :, 0:1] = z_t_slots
        # Detail cells are chosen once per call, so every denoising step sees the same tokens.
        selection = None
        if self.multiscale is not None:
            selection = self._multiscale_selection(latents_video[:, :, :, 0], num_main, generator=gen)
        # token_keep.score=structure: the layout depends only on the current frame, fixed for the whole call.
        structure = None
        if self.token_keep.get("score") == "structure":
            structure = self._structure_selection(latents_video[:, :, :, 0], token_scores, slot_present)
            token_scores = None

        action_ts, action_ds = self.action_scheduler.build_inference_schedule(
            num_inference_steps, self.device, latents_action.dtype,
        )

        video_ts, video_ds = self.video_scheduler.build_inference_schedule(
            num_inference_steps, self.device, latents_video.dtype,
        )
        # Optional decoupled schedule (default off): the future video is denoised in the first
        # MINIWAM_VIDEO_STEPS action steps only; 0 keeps it at pure noise ("policy mode").
        # Training samples the two noise levels independently, so every combination is in-distribution.
        video_steps = os.environ.get("MINIWAM_VIDEO_STEPS")
        if video_steps is not None:
            video_steps = int(video_steps)
            if not 0 <= video_steps <= num_inference_steps:
                raise ValueError(f"MINIWAM_VIDEO_STEPS must be in [0, {num_inference_steps}], got {video_steps}")
            if video_steps > 0:
                short_ts, short_ds = self.video_scheduler.build_inference_schedule(
                    video_steps, self.device, latents_video.dtype)
        # Exact inference caching (MINIWAM_INFER_CACHE=1, default off): the clean current-frame tokens and
        # the context keys/values are computed once per call instead of once per denoising step.
        # Not available with per-step token choices (action_attention) or multi-scale tokens.
        mot_cache = None
        if os.environ.get("MINIWAM_INFER_CACHE", "0") == "1":
            if self.multiscale is not None or self.token_keep.get("score") == "action_attention":
                raise ValueError("MINIWAM_INFER_CACHE needs a token layout that is fixed within one call.")
            if self.memory is not None and self.memory.read_layer is not None:
                raise ValueError("MINIWAM_INFER_CACHE is not available with memory.read (the read is a layer hook).")
            if structure is not None:
                raise ValueError("MINIWAM_INFER_CACHE does not support token_keep.score=structure (per-sample "
                                 "current / future split).")
            mot_cache = {}
        compile_mode = os.environ.get("MINIWAM_INFER_COMPILE")
        if mot_cache is not None and compile_mode and getattr(self.mot, "forward_replay_compiled", None) is None:
            # Compile the recording step and the per-step replay (fixed shapes within a deployment);
            # e.g. "reduce-overhead" captures each as a CUDA graph.
            self.mot.forward_replay_compiled = torch.compile(self.mot.forward_replay, mode=compile_mode, dynamic=False)
            self.mot.forward_record_compiled = torch.compile(self.mot.forward_record, mode=compile_mode, dynamic=False)
        for i in range(num_inference_steps):
            if video_steps is None:
                timestep_video = video_ts[i].expand(batch_size)
            elif i < video_steps:
                timestep_video = short_ts[i].expand(batch_size)
            elif video_steps == 0:
                timestep_video = video_ts[0].expand(batch_size)
            else:
                timestep_video = torch.zeros_like(video_ts[0]).expand(batch_size)
            timestep_action = action_ts[i].expand(batch_size)
            pred_video, pred_action = self._predict_video_action(
                latents_video,
                latents_action,
                timestep_video,
                timestep_action,
                text_ctx,
                ctx_mask,
                slot_present,
                slot_ids,
                token_scores=token_scores,
                multiscale_selection=selection,
                mot_cache=mot_cache,
                binding=binding,
                memory=memory,
                structure=structure,
            )
            if video_steps is None:
                latents_video = self.video_scheduler.step(pred_video, video_ds[i], latents_video)
            elif i < video_steps:
                latents_video = self.video_scheduler.step(pred_video, short_ds[i], latents_video)
            latents_video[:, :, :, 0:1] = z_t_slots
            latents_action = self.action_scheduler.step(pred_action, action_ds[i], latents_action)

        actions_cpu = latents_action.detach().cpu().float()
        if not return_video:
            return actions_cpu
        if structure is not None:
            # Future positions without a token are taken as unchanged: the current frame.
            future = structure["future_mask"].reshape(batch_size, num_slots, 1, 1, height, width)
            latents_video[:, :, :, 1:] = torch.where(future, latents_video[:, :, :, 1:], latents_video[:, :, :, :1])
        z_fwd_pred = latents_video[:, :, :, 1:].detach().cpu().float()
        z_fwd_main_pred = z_fwd_pred[:, :num_main]
        z_fwd_wrist_pred = z_fwd_pred[:, num_main:num_main + num_wrist]
        return {
            "actions": actions_cpu,
            "z_fwd_main_pred": z_fwd_main_pred,
            "z_fwd_wrist_pred": z_fwd_wrist_pred,
        }

    @classmethod
    def from_config(
        cls,
        cfg: dict,
        default_num_future_frames: int,
    ) -> "MiniWAMNativeFeatureModel":
        mot_cfg = cfg.get("mot", {})
        mv_cfg = cfg.get("multi_view_latent_encoder", {})
        num_heads = mot_cfg.get("num_heads", 12)
        attn_head_dim = mot_cfg.get("attn_head_dim", 128)
        num_layers = mot_cfg.get("num_layers", 12)

        vdit_cfg = cfg.get("video_dit", {})
        frame0_patch_size = vdit_cfg.get("frame0_patch_size")
        if frame0_patch_size is not None and str(
            cfg.get("visual_encoder", {}).get("type", "wan_vae")
        ).lower() != "dinov3":
            raise ValueError(
                "video_dit.frame0_patch_size reproduces the PRISM model's per-patch DINOv3 "
                "current-frame tokens; Wan-VAE native and PRISM arms already share the "
                "2x2 current-frame patching."
            )
        video_dit = VideoDiT(
            hidden_dim=vdit_cfg.get("hidden_dim", 1536),
            in_channels=vdit_cfg.get("in_channels", 16),
            out_channels=vdit_cfg.get("out_channels", 16),
            ffn_dim=vdit_cfg.get("ffn_dim", 6144),
            text_dim=vdit_cfg.get("text_dim", 4096),
            freq_dim=vdit_cfg.get("freq_dim", 256),
            eps=vdit_cfg.get("eps", 1e-6),
            patch_size=tuple(vdit_cfg.get("patch_size", [1, 2, 2])),
            num_heads=num_heads,
            attn_head_dim=attn_head_dim,
            num_layers=num_layers,
            video_attention_mask_mode=vdit_cfg.get("video_attention_mask_mode", "first_frame_causal"),
            use_gradient_checkpointing=vdit_cfg.get("use_gradient_checkpointing", True),
            rope_table_size=vdit_cfg.get("rope_table_size", 1024),
            frame0_patch_size=frame0_patch_size,
        )
        adit_cfg = cfg.get("action_dit", {})
        action_dit = ActionDiT(
            hidden_dim=adit_cfg.get("hidden_dim", 1536),
            action_dim=adit_cfg.get("action_dim", 7),
            ffn_dim=adit_cfg.get("ffn_dim", 6144),
            text_dim=adit_cfg.get("text_dim", 4096),
            freq_dim=adit_cfg.get("freq_dim", 256),
            eps=adit_cfg.get("eps", 1e-6),
            num_heads=num_heads,
            attn_head_dim=attn_head_dim,
            num_layers=num_layers,
            use_gradient_checkpointing=adit_cfg.get("use_gradient_checkpointing", True),
        )
        ctx_cfg = cfg.get("context_encoder", {})
        context_encoder = ContextEncoder(
            text_dim=ctx_cfg.get("text_dim", 4096),
            hidden_dim=ctx_cfg.get("hidden_dim", 1536),
            proprio_dim=ctx_cfg.get("proprio_dim"),
        )
        mot = MoT(
            mixtures={"video": video_dit, "action": action_dit},
            mot_checkpoint_mixed_attn=mot_cfg.get("checkpoint_mixed_attn", True),
        )
        vs_cfg = cfg.get("video_scheduler", {})
        video_scheduler = FlowMatchScheduler(
            num_train_timesteps=vs_cfg.get("num_train_timesteps", 1000),
            shift=vs_cfg.get("train_shift", 5.0),
        )
        as_cfg = cfg.get("action_scheduler", {})
        action_scheduler = FlowMatchScheduler(
            num_train_timesteps=as_cfg.get("num_train_timesteps", 1000),
            shift=as_cfg.get("train_shift", 5.0),
        )
        loss_cfg = cfg.get("loss", {})
        visual_cfg = dict(cfg.get("visual_encoder", {}))
        visual_type = str(visual_cfg.get("type", "wan_vae")).lower()
        return cls(
            video_dit=video_dit,
            action_dit=action_dit,
            context_encoder=context_encoder,
            mot=mot,
            video_scheduler=video_scheduler,
            action_scheduler=action_scheduler,
            independent_timesteps=cfg.get("independent_timesteps", True),
            lambda_video=loss_cfg.get("lambda_video", 1.0),
            lambda_action=loss_cfg.get("lambda_action", 1.0),
            default_num_future_frames=int(default_num_future_frames),
            max_main_slots=mv_cfg.get("max_main_slots", 2),
            max_wrist_slots=mv_cfg.get("max_wrist_slots", 1),
            camera_rope_slot_stride=mv_cfg.get("camera_rope_slot_stride", 32),
            visual_encoder_type=visual_type,
            visual_encoder_metadata=visual_cfg,
            current_rgb_conditioning=cfg.get("current_rgb_conditioning", "self_attention"),
            explicit_geometry=cfg.get("explicit_geometry"),
            token_keep=_load_token_keep(cfg.get("token_keep")),
            multiscale=_load_multiscale(cfg.get("multiscale")),
        )
