"""Current Wan-VAE patches as fixed RGB context for both MoT experts."""
import copy

import torch
from torch import nn


class RGBContextTokens(nn.Module):
    def __init__(self, patch_embedding, max_slots, rgb_channels=None):
        super().__init__()
        self.projection = copy.deepcopy(patch_embedding)
        if rgb_channels is not None and rgb_channels != patch_embedding.in_channels:
            self.projection = nn.Conv3d(rgb_channels, patch_embedding.out_channels,
                kernel_size=patch_embedding.kernel_size, stride=patch_embedding.stride,
                padding=patch_embedding.padding, bias=patch_embedding.bias is not None)
        dim = patch_embedding.out_channels
        if dim % 4:
            raise ValueError("RGB context width must be divisible by four.")
        self.camera = nn.Parameter(torch.randn(max_slots, dim) * 0.02)
        self.modality = nn.Parameter(torch.randn(2, dim) * 0.02)

    def forward(self, current, slot_ids, present, context, mask):
        batch, slots = current.shape[:2]
        patches = self.projection(current.flatten(0, 1))
        _, dim, time, height, width = patches.shape
        if time != 1:
            raise ValueError("RGB context must contain exactly one current frame.")
        frequency = 10000.0 ** (-torch.arange(dim // 4, device=patches.device).float() / (dim // 4))
        y = torch.arange(height, device=patches.device).float()[:, None] * frequency
        x = torch.arange(width, device=patches.device).float()[:, None] * frequency
        position = torch.cat((
            y.sin()[:, None].expand(height, width, -1),
            y.cos()[:, None].expand(height, width, -1),
            x.sin()[None].expand(height, width, -1),
            x.cos()[None].expand(height, width, -1),
        ), dim=-1).reshape(1, 1, height * width, dim).to(patches)
        tokens = patches.flatten(2).transpose(1, 2).reshape(batch, slots, height * width, dim)
        camera = self.camera[list(slot_ids)].to(tokens)[None, :, None]
        tokens = tokens + position + camera + self.modality[0].to(tokens)
        rgb_mask = present.to(device=mask.device, dtype=torch.bool).unsqueeze(-1)
        rgb_mask = rgb_mask.expand(batch, slots, height * width).reshape(batch, -1)
        return (
            torch.cat((tokens.flatten(1, 2), context + self.modality[1].to(context)), dim=1),
            torch.cat((rgb_mask, mask), dim=1),
        )
