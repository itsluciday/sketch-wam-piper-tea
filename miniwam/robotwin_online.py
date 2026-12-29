"""RoboTwin 2.0 Edge-DINO training with every DINOv3 feature computed online.

The fixed RoboTwin split has 548,985 frames x 3 cameras. Caching DINOv3 features as the LIBERO line does (0.3 MB
per image, once for the edge maps and once for RGB) would need about 1 TB, so nothing is cached as features.
The dataset reads two compact frame packs and the trainer encodes them with the frozen DINOv3 backbone:

  data.online_edge.edge_root   <task>/episode_<id>/<camera>.pngpack   8-bit LDC soft edge maps (edge_pack_v1)
                               <task>/episode_<id>/token_scores.pt    {camera: [T,196]} Edge occupancy
  data.online_edge.rgb_root    <task>/episode_<id>/<camera>.jpgpack   source JPEG buffers (jpeg_pack_v1)

(written by data/robotwin_prep_20261128/cache_edge_soft.py and pack_rgb.py). `features_root` holds the episodes
of scripts/data/extract_dataset_feature_robotwin.py --no-visual-features: actions, proprio, text features,
statistics and the DINOv3 feature contract, without dino_features.pt.

Per sample and camera slot (main = cam_head, wrist = cam_left_wrist, cam_right_wrist):
  edge_pixels_*          edge map of frame t                      -> z_t_*    video tokens
  edge_future_pixels_*   edge map of frame min(t + 1 + k, T - 1)  -> z_fwd_*  future target, k from
                         model.native_future_latent_indices (the target-frame rule of the cached LIBERO line)
  rgb_pixels_*           RGB of frame t                           -> z_rgb_*  cross-attention context
  token_score_*          Edge occupancy of frame t (token_keep.score=external, dense_ratio)
With explicit_geometry.memory (content memory, miniwam/models/memory.py) the RGB groups are instead, head camera only:
  rgb_memory_pixels_main RGB of an earlier frame m of the episode  -> z_mem_main      memory tokens (the only RGB input)
  rgb_pixels_main        RGB of frame t                            -> z_rgb_main      target of the recall loss
  rgb_future_pixels_main RGB of the future frame                   -> z_rgb_fwd_main  target of the carry loss
  memory_age             t - m (models.memory.memory_frame draws m)
  edge_memory_pixels_main edge map of frame m (memory.edge: true)  -> z_mem_edge_main memory tokens, structure part
Pixels are the output of the frozen DINOv3 image processor, computed exactly as DINOv3FrameEncoder.preprocess
does at inference: uint8 / 255 -> clamp -> processor(do_rescale=False). An edge map is its uint8 value repeated
into three channels, so inference has to quantize its LDC output the same way (quantize_edges).

With explicit_geometry.token_features=rgb (the RGB-token control) the video tokens and the future target are the
RGB frames instead of the edge maps.
"""
from __future__ import annotations

import json
import os
import resource
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch

from .dataset import MiniWAMPreextractedDataset
from .models.memory import memory_frame
from .online_rgb import OnlineRGBEncoder

EDGE_FORMAT, RGB_FORMAT = 'edge_pack_v1', 'jpeg_pack_v1'
_SUFFIX = {EDGE_FORMAT: 'pngpack', RGB_FORMAT: 'jpgpack'}


def quantize_edges(soft: torch.Tensor) -> torch.Tensor:
    """LDC edge probabilities in [0,1] -> the uint8 values stored in the edge pack (round(p * 255)).

    Training reads these values back, so inference must pass its edge maps through this function before
    DINOv3 (and before edge_patch_occupancy, which the cache computes on value / 255).
    """
    return (soft.float() * 255).round().clamp(0, 255).to(torch.uint8)


def dino_pixels(images: torch.Tensor, processor) -> torch.Tensor:
    """uint8 [N,3,H,W] -> FP32 pixel_values [N,3,S,S] with the arithmetic of DINOv3FrameEncoder.preprocess."""
    if images.dtype != torch.uint8 or images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f'Expected uint8 [N,3,H,W], got {images.dtype} {tuple(images.shape)}.')
    values = (images.float() / 255.0).clamp(0, 1)
    return processor(images=[frame for frame in values], return_tensors='pt', do_rescale=False)['pixel_values']


class FramePack:
    """Random access to single frames of per-episode, per-camera packs (encoded images back to back)."""

    def __init__(self, root, expected_format, max_open=8192):
        if expected_format not in _SUFFIX:
            raise ValueError(f'Unknown frame pack format {expected_format!r}.')
        self.root = Path(root)
        self.format = expected_format
        # The split has 7,500 files per pack. A first open costs 4-16 ms on the network file system, so every
        # worker keeps them all open (as far as the descriptor limit allows; two packs share it).
        soft_limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
        self.max_open = max(64, min(int(max_open), (soft_limit - 1024) // 2))
        self._files = OrderedDict()
        self._offsets = {}
        self._frames = {}

    def __getstate__(self):
        state = dict(self.__dict__)
        state['_files'] = OrderedDict()
        return state

    def directory(self, key):
        task, episode_id = key
        return self.root / task / f'episode_{episode_id}'

    def check_manifest(self, episodes):
        manifest = json.loads((self.root / 'manifest.json').read_text())
        if manifest.get('format') != self.format or int(manifest.get('episodes', 0)) < episodes or manifest.get('missing'):
            raise ValueError(f'Frame pack manifest does not cover {episodes} episodes: {self.root}')

    def check_episode(self, key, num_frames, cameras):
        """Bind one episode to its pack; returns the camera resolution [H,W]."""
        directory = self.directory(key)
        meta = json.loads((directory / 'metadata.json').read_text())
        if (meta.get('format') != self.format or int(meta['num_frames']) != int(num_frames)
                or meta.get('task') != key[0] or meta.get('episode_id') != key[1]):
            raise ValueError(f'Frame pack does not match episode {key} with {num_frames} frames: {directory}')
        missing = [camera for camera in cameras if camera not in meta['cameras']]
        if missing:
            raise ValueError(f'Frame pack {directory} lacks cameras {missing}.')
        self._frames[key] = int(num_frames)
        return list(meta['resolution'])

    def load(self, key, camera, frame_idx):
        """One frame as uint8: [H,W] for an edge pack, [H,W,3] RGB for a JPEG pack."""
        name = (key, camera)
        entry = self._files.pop(name, None)
        if entry is None:
            directory = self.directory(key)
            fd = os.open(directory / f'{camera}.{_SUFFIX[self.format]}', os.O_RDONLY)
            try:
                offsets = self._offsets.get(name)
                if offsets is None:
                    offsets = np.load(directory / f'{camera}.offsets.npy', allow_pickle=False)
                    if (offsets.shape != (self._frames[key] + 1,) or offsets[0] != 0
                            or np.any(np.diff(offsets) <= 0) or offsets[-1] != os.fstat(fd).st_size):
                        raise ValueError(f'Incomplete frame pack: {directory}/{camera}')
                    self._offsets[name] = offsets
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
            except Exception:
                os.close(fd)
                raise
            entry = (fd, offsets)
        self._files[name] = entry
        while len(self._files) > self.max_open:
            _, (old_fd, _) = self._files.popitem(last=False)
            os.close(old_fd)
        fd, offsets = entry
        if not 0 <= frame_idx < len(offsets) - 1:
            raise IndexError(f'Frame {frame_idx} outside {self.directory(key)}/{camera}')
        start, end = int(offsets[frame_idx]), int(offsets[frame_idx + 1])
        data = os.pread(fd, end - start, start)
        if len(data) != end - start:
            raise OSError(f'Short frame read: {self.directory(key)}/{camera}, frame {frame_idx}')
        if self.format == EDGE_FORMAT:
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            valid = image is not None and image.ndim == 2 and image.dtype == np.uint8
        else:
            # XPolicyLab decode_image_bit: the decoded array is used as RGB, without a channel swap.
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            valid = image is not None and image.ndim == 3 and image.dtype == np.uint8
        if not valid:
            raise ValueError(f'Invalid frame: {self.directory(key)}/{camera}, frame {frame_idx}')
        return image

    def close(self):
        for fd, _ in self._files.values():
            os.close(fd)
        self._files.clear()

    def __del__(self):
        self.close()


class RoboTwinEdgeDinoOnlineDataset(MiniWAMPreextractedDataset):
    """See the module docstring. Samples carry preprocessed pixels; OnlineEdgeEncoder turns them into features."""

    def __init__(self, *, geometry_config, online_edge, **kwargs):
        self.token_features = geometry_config.get('token_features', 'edge')
        if self.token_features not in ('edge', 'rgb'):
            raise ValueError(f"explicit_geometry.token_features must be 'edge' or 'rgb', got {self.token_features!r}")
        # Appearance binding with the conservation loss (explicit_geometry.binding.transport.weight > 0, default
        # 0.1; miniwam/models/binding.py) also needs the RGB frame at the future step: rgb_future_pixels_* -> z_rgb_fwd_*.
        binding = geometry_config.get('binding')
        self.future_rgb = binding is not None and float((binding.get('transport') or {}).get('weight', 0.1)) > 0
        if self.future_rgb and self.token_features != 'edge':
            raise ValueError('explicit_geometry.binding requires token_features=edge.')
        # Content memory: see the module docstring. The current RGB frame is a training target, never an input.
        memory = geometry_config.get('memory')
        self.memory = None
        if memory is not None:
            if self.token_features != 'edge' or binding is not None:
                raise ValueError('explicit_geometry.memory requires token_features=edge and no binding.')
            self.memory = (float(memory.get('first_prob', 0.25)), int(memory.get('min_age', 16)))
        self.memory_edge = memory is not None and bool(memory.get('edge', False))
        max_open = int(online_edge.get('max_open_files', 8192))
        self.edge_pack = FramePack(online_edge['edge_root'], EDGE_FORMAT, max_open)
        self.rgb_pack = FramePack(online_edge['rgb_root'], RGB_FORMAT, max_open)
        self.processor = None
        super().__init__(**kwargs)
        if self.visual_encoder_type != 'dinov3':
            raise ValueError('RoboTwinEdgeDinoOnlineDataset requires DINOv3 features.')
        subset = self.future_latent_indices
        if subset is None or len(subset) != 1:
            raise ValueError('Online Edge-DINO supports exactly one native future frame (native_future_latent_indices).')
        self.future_offset = 1 + int(subset[0])
        if online_edge.get('require_manifest', True):
            self.edge_pack.check_manifest(len(self.episode_dirs))
            self.rgb_pack.check_manifest(len(self.episode_dirs))
        self.episode_keys, self.episode_cameras, self.episode_frames = [], [], []
        for ep in self.episode_dirs:
            meta = json.loads((ep / 'metadata.json').read_text())
            key = (str(meta['task_name']), str(meta['source_episode_id']))
            cameras = {'main': tuple(meta['main_camera_keys']), 'wrist': tuple(meta['wrist_camera_keys'])}
            total = int(meta['num_raw_frames'])
            every = cameras['main'] + cameras['wrist']
            if self.edge_pack.check_episode(key, total, every) != self.rgb_pack.check_episode(key, total, every):
                raise ValueError(f'Edge and RGB packs have different resolutions: {key}')
            self.episode_keys.append(key)
            self.episode_cameras.append(cameras)
            self.episode_frames.append(total)

    @classmethod
    def _inspect_multiview_episode(cls, ep_dir, action_dim, proprio_dim, num_future_frames,
                                   visual_encoder_type='dinov3', future_rgb_horizon=None,
                                   temporal_downsample_factor=4, visual_encoder_config=None):
        """The checks of _inspect_dino_episode for an episode without dino_features.pt."""
        if visual_encoder_type != 'dinov3':
            raise ValueError('Online Edge-DINO episodes are DINOv3 episodes.')
        meta_path = Path(ep_dir) / 'metadata.json'
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        for key in ('dataset_name', 'num_main_slots', 'num_wrist_slots', 'num_raw_frames', 'task_name',
                    'source_episode_id', 'main_camera_keys', 'wrist_camera_keys', 'dinov3'):
            if key not in meta:
                raise KeyError(f'{meta_path} is missing required metadata key {key!r}.')
        if meta.get('visual_feature_storage') != 'online':
            raise ValueError(f'{meta_path} was not extracted with --no-visual-features (visual_feature_storage=online).')
        total = int(meta['num_raw_frames'])
        num_main, num_wrist = int(meta['num_main_slots']), int(meta['num_wrist_slots'])
        if len(meta['main_camera_keys']) != num_main or len(meta['wrist_camera_keys']) != num_wrist:
            raise ValueError(f'{meta_path} camera keys do not match its slot counts.')
        dino_meta = meta['dinov3']
        if visual_encoder_config:
            feature = visual_encoder_config.get('feature', {}) or {}
            layers = feature.get('layers', {}) or {}
            expected = {
                'architecture': visual_encoder_config.get('architecture'),
                'pretraining': visual_encoder_config.get('pretraining'),
                'model_id': visual_encoder_config.get('model_id'),
                'revision': visual_encoder_config.get('revision'),
                'resolved_revision': visual_encoder_config.get('resolved_revision', visual_encoder_config.get('revision')),
                'input_size': visual_encoder_config.get('input_size'),
                'feature_type': feature.get('type'),
                'feature_normalization': feature.get('normalization'),
                'l2_normalize': feature.get('l2_normalize'),
                'include_cls': feature.get('include_cls'),
                'include_registers': feature.get('include_registers'),
                'feature_layers': layers.get('mode'),
                'compute_dtype': visual_encoder_config.get('compute_dtype'),
                'boundary_dtype': feature.get('output_dtype'),
            }
            mismatches = {key: (dino_meta.get(key), value) for key, value in expected.items()
                          if value is not None and dino_meta.get(key) != value}
            if mismatches:
                raise ValueError(f'DINO contract mismatch in {meta_path}: {mismatches}.')
        cls._validate_text_embed(Path(ep_dir))
        cls._validate_actions(Path(ep_dir), total, action_dim)
        if proprio_dim is not None:
            proprio = np.load(Path(ep_dir) / 'proprio.npy', mmap_mode='r')
            if proprio.shape != (total, proprio_dim):
                raise ValueError(f'Invalid proprio shape {proprio.shape} in {ep_dir}.')
        return (num_main, num_wrist), str(meta['dataset_name'])

    def _processor(self):
        if self.processor is None:
            from transformers import AutoImageProcessor
            config = self.visual_encoder_config
            self.processor = AutoImageProcessor.from_pretrained(config['model_id'], revision=config.get('revision'))
        return self.processor

    def _edge_frames(self, key, cameras, frame_idx):
        """uint8 [V,3,H,W]: each edge map repeated into three channels."""
        maps = np.stack([self.edge_pack.load(key, camera, frame_idx) for camera in cameras])
        return torch.from_numpy(maps)[:, None].expand(-1, 3, -1, -1)

    def _rgb_frames(self, key, cameras, frame_idx):
        """uint8 [V,3,H,W] RGB."""
        frames = np.stack([self.rgb_pack.load(key, camera, frame_idx) for camera in cameras])
        return torch.from_numpy(frames).permute(0, 3, 1, 2)

    def load_visual_sample(self, idx):
        _, ep_idx, frame_idx = self._resolve_sample_index(idx)
        key, cameras = self.episode_keys[ep_idx], self.episode_cameras[ep_idx]
        future_idx = min(frame_idx + self.future_offset, self.episode_frames[ep_idx] - 1)
        scores = self._cached_file(self.edge_pack.directory(key) / 'token_scores.pt')
        tokens = self._edge_frames if self.token_features == 'edge' else self._rgb_frames
        groups, sample = [], {}
        for role in ('main', 'wrist'):
            names = cameras[role]
            slots = self.num_main_slots if role == 'main' else self.num_wrist_slots
            if len(names) != slots:
                raise ValueError(f'Online Edge-DINO needs every episode to fill all {role} slots: {key}')
            if self.memory is None:
                groups.append((f'rgb_pixels_{role}', self._rgb_frames(key, names, frame_idx)))
            elif role == 'main':
                u_first, u_age = torch.rand(2).tolist()
                memory_idx = memory_frame(frame_idx, *self.memory, u_first, u_age)
                groups.append(('rgb_memory_pixels_main', self._rgb_frames(key, names, memory_idx)))
                if self.memory_edge:
                    groups.append(('edge_memory_pixels_main', self._edge_frames(key, names, memory_idx)))
                groups.append(('rgb_pixels_main', self._rgb_frames(key, names, frame_idx)))
                groups.append(('rgb_future_pixels_main', self._rgb_frames(key, names, future_idx)))
                sample['memory_age'] = torch.tensor(frame_idx - memory_idx, dtype=torch.long)
            if self.token_features == 'edge':
                groups.append((f'edge_pixels_{role}', tokens(key, names, frame_idx)))
                groups.append((f'edge_future_pixels_{role}', tokens(key, names, future_idx)))
                if self.future_rgb:
                    groups.append((f'rgb_future_pixels_{role}', self._rgb_frames(key, names, future_idx)))
            else:
                groups.append((f'rgb_future_pixels_{role}', tokens(key, names, future_idx)))
            sample[f'{role}_present'] = torch.ones(slots, dtype=torch.bool)
            sample[f'token_score_{role}'] = torch.stack([scores[camera][frame_idx].float() for camera in names])
        # One processor call for all frames of the sample (they share the camera resolution).
        pixels = dino_pixels(torch.cat([frames for _, frames in groups]), self._processor())
        offset = 0
        for name, frames in groups:
            sample[name] = pixels[offset:offset + frames.shape[0]]
            offset += frames.shape[0]
        return sample

    @staticmethod
    def collator():
        return RoboTwinOnlineCollator()


class RoboTwinOnlineCollator:
    """Stack the samples of RoboTwinEdgeDinoOnlineDataset; text is padded to the longest instruction."""

    def __call__(self, batch):
        keys = set(batch[0])
        for index, sample in enumerate(batch):
            if set(sample) != keys:
                raise ValueError(f'Sample {index} has keys {sorted(sample)}, expected {sorted(keys)}.')
        out = {key: torch.stack([sample[key] for sample in batch]) for key in keys - {'text_embeds', 'text_mask'}}
        length = max(sample['text_embeds'].shape[0] for sample in batch)
        embeds = torch.zeros(len(batch), length, batch[0]['text_embeds'].shape[1])
        masks = torch.zeros(len(batch), length, dtype=torch.bool)
        for index, sample in enumerate(batch):
            count = sample['text_embeds'].shape[0]
            embeds[index, :count] = sample['text_embeds']
            masks[index, :count] = sample['text_mask']
        out.update(text_embeds=embeds, text_mask=masks)
        return out


class OnlineEdgeEncoder(OnlineRGBEncoder):
    """Frozen DINOv3 for the three pixel groups of a batch: z_t_* (edges), z_fwd_* (future edges), z_rgb_*."""

    TARGETS = (('edge_pixels', 'z_t'), ('edge_future_pixels', 'z_fwd'), ('rgb_pixels', 'z_rgb'))

    def encode_batch(self, batch):
        if 'edge_pixels_main' not in batch:           # token_features=rgb: the RGB-token path of OnlineRGBEncoder
            return super().encode_batch(batch)
        result = dict(batch)
        targets = self.TARGETS
        if 'rgb_future_pixels_main' in batch:           # appearance binding / content memory: future RGB features
            targets = targets + (('rgb_future_pixels', 'z_rgb_fwd'),)
        if 'rgb_memory_pixels_main' in batch:           # content memory: RGB features of the memory frame
            targets = targets + (('rgb_memory_pixels', 'z_mem'),)
        if 'edge_memory_pixels_main' in batch:          # memory.edge: edge features of the memory frame
            targets = targets + (('edge_memory_pixels', 'z_mem_edge'),)
        # The content memory has its RGB groups for the head camera only.
        groups = [(source, target, role) for source, target in targets for role in ('main', 'wrist')
                  if f'{source}_{role}' in result]
        frames, shapes = [], []
        for source, _, role in groups:
            pixels = result.pop(f'{source}_{role}')
            if pixels.ndim != 5:
                raise ValueError(f'Expected {source}_{role} [B,V,3,224,224], got {tuple(pixels.shape)}.')
            shapes.append(pixels.shape[:2])
            frames.append(pixels.flatten(0, 1))
        encoded = self.encode_pixels(torch.cat(frames, dim=0))
        offset = 0
        for (source, target, role), (batch_size, slots) in zip(groups, shapes):
            count = batch_size * slots
            features = encoded[offset:offset + count].reshape(batch_size, slots, 196, 768)
            present = result[f'{role}_present'].to(device=features.device, dtype=torch.bool)
            features = features.masked_fill(~present[..., None, None], 0)
            result[f'{target}_{role}'] = features[:, :, None] if target == 'z_fwd' else features
            offset += count
        return result
