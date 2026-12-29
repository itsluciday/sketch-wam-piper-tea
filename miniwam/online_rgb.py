"""Frozen DINOv3 RGB context computed on each training rank."""

from __future__ import annotations

import torch

from miniwam.models.dinov3 import DINOv3FrameEncoder, DINO_MINIWAM_DTYPE


class OnlineRGBEncoder:
    """Encode CPU-preprocessed current frames before ``batch_to_device``.

    ``rgb_pixels_main`` and ``rgb_pixels_wrist`` contain FP32 image-processor
    output with shape [B, V, 3, 224, 224]. The DINO backbone is deliberately
    independent of the trainable model, optimizer, and training checkpoints.
    """

    def __init__(self, visual_encoder_config, *, device, chunk_size=128):
        self.device = torch.device(device)
        self.chunk_size = int(chunk_size)
        if self.chunk_size < 1:
            raise ValueError('Online RGB chunk_size must be positive.')
        cfg = visual_encoder_config
        if not cfg.get('frozen', True):
            raise ValueError('Online RGB context requires a frozen DINO encoder.')
        self.encoder = DINOv3FrameEncoder(
            architecture=cfg.get('architecture', 'vitb16'),
            pretraining=cfg.get('pretraining', 'lvd1689m'),
            model_id=cfg['model_id'],
            revision=cfg.get('resolved_revision') or cfg.get('revision'),
            input_size=cfg.get('input_size', 224),
            frozen=True,
        ).to(device=self.device, dtype=torch.float32).eval()
        self.encoder.requires_grad_(False)

    @torch.no_grad()
    def encode_pixels(self, pixels):
        """Return ordinary BF16 tensors that the policy can use in autograd."""
        if pixels.ndim != 4 or tuple(pixels.shape[1:]) != (3, 224, 224):
            raise ValueError(f'Expected preprocessed RGB [N,3,224,224], got {tuple(pixels.shape)}.')
        if pixels.dtype != torch.float32:
            raise ValueError(f'RGB pixel_values must remain FP32, got {pixels.dtype}.')
        features = []
        with torch.autocast(device_type=self.device.type, enabled=False):
            for chunk in pixels.split(self.chunk_size):
                chunk = chunk.to(device=self.device, non_blocking=True)
                output = self.encoder.backbone(pixel_values=chunk)
                hidden = output['last_hidden_state'] if isinstance(output, dict) else output.last_hidden_state
                tokens = hidden[:, 1 + self.encoder.num_register_tokens:]
                if tokens.dtype != torch.float32 or tuple(tokens.shape[1:]) != (196, 768):
                    raise RuntimeError(f'Unexpected online DINO features {tokens.shape}, {tokens.dtype}.')
                features.append(tokens.to(dtype=DINO_MINIWAM_DTYPE))
        return torch.cat(features, dim=0)

    def encode_batch(self, batch):
        """Replace preprocessed RGB frames with the model's z_rgb_* inputs.

        With rgb_future_pixels_* in the batch (explicit_geometry.token_features=rgb, the RGB control), the
        RGB features also become the video tokens: z_t_* = z_rgb_* and z_fwd_* = features of the future frame.
        """
        result = dict(batch)
        if 'rgb_memory_pixels_main' in result:
            return self._encode_memory(result)
        groups = [(f'rgb_pixels_{role}', role, False) for role in ('main', 'wrist')]
        groups += [(f'rgb_future_pixels_{role}', role, True) for role in ('main', 'wrist')
                   if f'rgb_future_pixels_{role}' in result]
        frames, shapes = [], []
        for key, role, _ in groups:
            pixels = result.pop(key)
            if pixels.ndim != 5:
                raise ValueError(f'Expected {key} [B,V,3,224,224], got {tuple(pixels.shape)}.')
            shapes.append(pixels.shape[:2])
            frames.append(pixels.flatten(0, 1))
        encoded = self.encode_pixels(torch.cat(frames, dim=0))
        offset = 0
        rgb_tokens = len(groups) > 2
        for (key, role, future), (batch_size, slots) in zip(groups, shapes):
            count = batch_size * slots
            features = encoded[offset:offset + count].reshape(batch_size, slots, 196, 768)
            present = result[f'{role}_present'].to(device=features.device, dtype=torch.bool)
            features = features.masked_fill(~present[..., None, None], 0)
            if future:
                result[f'z_fwd_{role}'] = features[:, :, None]
            else:
                result[f'z_rgb_{role}'] = features
                if rgb_tokens:
                    result[f'z_t_{role}'] = features
            offset += count
        return result

    MEMORY_GROUPS = (('rgb_memory_pixels_main', 'z_mem_main'), ('rgb_pixels_main', 'z_rgb_main'),
                     ('rgb_future_pixels_main', 'z_rgb_fwd_main'))

    def _encode_memory(self, result):
        """Content memory on the cached-edge line (EdgeDinoDataset with explicit_geometry.memory).

        The video tokens and their future target stay the cached edge features. The three RGB groups of the main
        camera become z_mem_main (memory tokens), z_rgb_main (recall target) and z_rgb_fwd_main (carry target),
        [B,V,196,768] each, as OnlineEdgeEncoder produces them on the RoboTwin line.
        """
        if any(key in result for key in ('rgb_pixels_wrist', 'rgb_future_pixels_wrist')):
            raise ValueError('A content-memory batch carries RGB frames of the main camera only.')
        frames, shapes = [], []
        for source, _ in self.MEMORY_GROUPS:
            pixels = result.pop(source)
            if pixels.ndim != 5:
                raise ValueError(f'Expected {source} [B,V,3,224,224], got {tuple(pixels.shape)}.')
            shapes.append(pixels.shape[:2])
            frames.append(pixels.flatten(0, 1))
        encoded = self.encode_pixels(torch.cat(frames, dim=0))
        offset = 0
        for (_, target), (batch_size, slots) in zip(self.MEMORY_GROUPS, shapes):
            count = batch_size * slots
            features = encoded[offset:offset + count].reshape(batch_size, slots, 196, 768)
            present = result['main_present'].to(device=features.device, dtype=torch.bool)
            result[target] = features.masked_fill(~present[..., None, None], 0)
            offset += count
        return result
