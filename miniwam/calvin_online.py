"""CALVIN (task ABC->D) Edge-DINO training with every DINOv3 feature computed online.

MiniWAM_real (2026-12-28): the same reader also serves the real-robot recordings, stored in the same format by
data/real_tea_20261228/prep_real.py (manifest entry dataset_key; actions and proprio are z-scored joint positions,
every action dimension is absolute, so a chunk is padded with its last target).

The language-annotated part of the ABC training split (17,870 segments, 1,071,743 frames of which 674,946 are
different, 30 Hz) is stored in a compact cache written by data/calvin_memread_20261221/prep_parts.py and
build_index.py; the overlapping segments share their frames:

  parts/part_XXX/<stream>.pack + <stream>.offsets.npy    encoded images back to back, offsets [F+1] int64
      rgb_main     the source PNG of the static camera (200x200, lossless, unchanged bytes)
      edge_main    8-bit LDC edge map of the static camera at 224x224 (grayscale PNG)
      edge_wrist   8-bit LDC edge map of the gripper camera at 224x224 (the 84x84 frame is enlarged first)
  index/index.npz                                        per segment: first official frame number, length, text id;
                                                         slot[official frame number] -> place in the concatenated parts,
                                                         part_offset [P+1]
  index/actions.npy, index/proprio.npy                   [F,7] normalized actions, [F,7] raw proprio (segment order)
  index/text_features.pt                                 UMT5 features of the unique instructions
  index/dataset_statistics.pkl, index/manifest.json

One view of a camera = its uint8 frame resized to 224x224 (`calvin_view`); LDC and DINOv3 both start from that view, in
training and at inference (scripts/eval/eval_calvin_miniwam.py uses the functions of this file). Groups of a sample are
those of RoboTwinEdgeDinoOnlineDataset with explicit_geometry.memory: edge tokens of both cameras at t and at
min(t + 1 + k, T - 1), RGB of the static camera at an earlier frame (`memory_frame`), at t and at the future frame (the
last two are loss targets only) and, with memory.edge, the edge map of the earlier frame. Frames travel to the GPU as
uint8; CalvinFrameEncoder applies the DINOv3 image normalization there.
"""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .models.memory import memory_frame
from .proprio import normalize_proprio
from .robotwin_online import OnlineEdgeEncoder

CALVIN_DATASET_KEY = 'calvin_task_ABC_D_lang'
CACHE_FORMAT = 'calvin_pack_v1'
VIEW_SIZE = 224
STREAMS = ('rgb_main', 'edge_main', 'edge_wrist')
PROPRIO_DIM = 7


def calvin_view(rgb: np.ndarray) -> np.ndarray:
    """uint8 [H,W,3] camera frame -> the uint8 [224,224,3] view that LDC and DINOv3 see."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f'Expected a uint8 [H,W,3] frame, got {rgb.dtype} {rgb.shape}.')
    return cv2.resize(np.ascontiguousarray(rgb), (VIEW_SIZE, VIEW_SIZE), interpolation=cv2.INTER_LINEAR)


def calvin_proprio(robot_obs: np.ndarray) -> np.ndarray:
    """robot_obs [...,15] -> [...,7]: tcp position, tcp euler angles, gripper opening width.

    The gripper points down, so the first euler angle sits at +-pi and jumps between the two ends; it is stored
    modulo 2 pi (continuous around pi). The third angle is centred at pi/2 and is wrapped to pi/2 +- pi. The joint
    angles and the last commanded gripper action (entry 14) are left out.
    """
    obs = np.asarray(robot_obs, dtype=np.float64)
    if obs.shape[-1] != 15:
        raise ValueError(f'CALVIN robot_obs has 15 entries, got {obs.shape}.')
    out = obs[..., :PROPRIO_DIM].copy()
    out[..., 3] = np.mod(out[..., 3], 2 * np.pi)
    out[..., 5] = np.mod(out[..., 5] + np.pi / 2, 2 * np.pi) - np.pi / 2
    return out.astype(np.float32)


class _Pack:
    """Random access to the images of one stream of one part."""

    def __init__(self, path: Path):
        self.path, self.fd, self.offsets = path, None, None

    def __getstate__(self):
        return {'path': self.path, 'fd': None, 'offsets': None}

    def read(self, index: int) -> np.ndarray:
        if self.fd is None:
            self.offsets = np.load(self.path.with_suffix('.offsets.npy'), mmap_mode='r')
            self.fd = os.open(self.path, os.O_RDONLY)
            os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_RANDOM)
        start, end = int(self.offsets[index]), int(self.offsets[index + 1])
        data = os.pread(self.fd, end - start, start)
        if len(data) != end - start:
            raise OSError(f'Short read in {self.path}, image {index}')
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.dtype != np.uint8:
            raise ValueError(f'Invalid image {index} in {self.path}')
        return image


class CalvinEdgeDinoDataset(Dataset):
    def __init__(self, *, geometry_config, online_calvin, runtime_protocol, action_dim, proprio_dim,
                 visual_encoder_config, token_keep=None, **_unused):
        self.root = Path(online_calvin['root'])
        index = self.root / 'index'
        manifest = json.loads((index / 'manifest.json').read_text())
        if manifest['format'] != CACHE_FORMAT or not manifest['complete']:
            raise ValueError(f'Incomplete CALVIN cache: {self.root}')
        if str(visual_encoder_config.get('type')) != 'dinov3' or int(visual_encoder_config.get('input_size')) != VIEW_SIZE:
            raise ValueError('The CALVIN cache needs DINOv3 at 224x224.')
        for key in ('ldc_source_sha256', 'ldc_weight_sha256'):
            if manifest['ldc'][key] != geometry_config[key]:
                raise ValueError(f'The CALVIN edge maps were made with another LDC ({key}).')
        if geometry_config.get('edge_quantization') != 'uint8':
            raise ValueError('CALVIN edge maps are stored as uint8: set explicit_geometry.edge_quantization=uint8.')
        if int(action_dim) != 7 or int(proprio_dim) != PROPRIO_DIM:
            raise ValueError(f'CALVIN uses 7 action and {PROPRIO_DIM} proprio dimensions, got {action_dim}, {proprio_dim}.')
        if token_keep:
            raise ValueError('CalvinEdgeDinoDataset loads no token scores: token_keep is not supported.')
        memory = geometry_config.get('memory')
        if memory is None or geometry_config.get('token_features', 'edge') != 'edge':
            raise ValueError('CalvinEdgeDinoDataset serves the edge-token model with explicit_geometry.memory.')
        self.memory = (float(memory['first_prob']), int(memory['min_age']))
        self.memory_edge = bool(memory.get('edge', False))
        subset = runtime_protocol.future_latent_indices
        if subset is None or len(subset) != 1:
            raise ValueError('Exactly one native future frame is supported (native_future_latent_indices).')
        self.future_offset = 1 + int(subset[0])
        self.action_horizon = int(runtime_protocol.action_horizon)

        with (index / 'dataset_statistics.pkl').open('rb') as handle:
            self.statistics = pickle.load(handle)
        stats = self.statistics[manifest.get('dataset_key', CALVIN_DATASET_KEY)]
        self.proprio_stats = stats['proprio']
        self.absolute = np.asarray(stats['absolute_action_mask'], dtype=bool)
        self.neutral = np.asarray(stats['neutral_action'], dtype=np.float32)
        table = np.load(index / 'index.npz')
        self.start, self.length, self.text, self.slot, self.part_offset = (
            table[k] for k in ('start', 'length', 'text', 'slot', 'part_offset'))
        self.offset = np.concatenate(([0], np.cumsum(self.length)))
        self.frames = int(self.offset[-1])
        self.episode_of = np.repeat(np.arange(len(self.length), dtype=np.int32), self.length)
        self.actions = np.load(index / 'actions.npy', mmap_mode='r')
        self.proprio = np.load(index / 'proprio.npy', mmap_mode='r')
        if len(self.actions) != self.frames or len(self.proprio) != self.frames or self.frames != manifest['frames']:
            raise ValueError('CALVIN index arrays disagree on the number of frames.')
        text = torch.load(index / 'text_features.pt', map_location='cpu', weights_only=True, mmap=True)
        self.text_context, self.text_mask = text['context'], text['mask']
        parts = [self.root / 'parts' / name for name in manifest['parts']]
        self.packs = [{s: _Pack(p / f'{s}.pack') for s in STREAMS} for p in parts]

    def __len__(self):
        return self.frames

    def _view(self, episode, stream, frame):
        """uint8 [3,224,224] of one frame."""
        slot = int(self.slot[int(self.start[episode]) + int(frame)])
        part = int(np.searchsorted(self.part_offset, slot, side='right')) - 1
        image = self.packs[part][stream].read(slot - int(self.part_offset[part]))
        if stream == 'rgb_main':
            image = calvin_view(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).transpose(2, 0, 1)
        else:
            if image.shape != (VIEW_SIZE, VIEW_SIZE):
                raise ValueError(f'Edge map of shape {image.shape} in {stream}')
            image = np.broadcast_to(image[None], (3, VIEW_SIZE, VIEW_SIZE))
        return torch.from_numpy(np.ascontiguousarray(image))[None]

    def _action_chunk(self, episode, frame):
        """Chunk from `frame`, padded past the segment end with zero motion and the last gripper command."""
        first = int(self.offset[episode]) + frame
        valid = min(self.action_horizon, int(self.length[episode]) - frame)
        chunk = np.empty((self.action_horizon, 7), dtype=np.float32)
        chunk[:valid] = self.actions[first:first + valid]
        chunk[valid:] = np.where(self.absolute, chunk[valid - 1], self.neutral)
        return torch.from_numpy(chunk), torch.arange(self.action_horizon) >= valid

    def __getitem__(self, idx):
        idx = int(idx)
        if not 0 <= idx < self.frames:
            raise IndexError(idx)
        episode = int(self.episode_of[idx])
        t = idx - int(self.offset[episode])
        future = min(t + self.future_offset, int(self.length[episode]) - 1)
        u_first, u_age = torch.rand(2).tolist()             # drawn identically with and without memory.edge
        earlier = memory_frame(t, *self.memory, u_first, u_age)
        actions, is_pad = self._action_chunk(episode, t)
        sample = dict(
            actions=actions, action_is_pad=is_pad,
            proprio=torch.from_numpy(normalize_proprio(np.array(self.proprio[idx]), self.proprio_stats).copy()),
            text_embeds=self.text_context[int(self.text[episode])], text_mask=self.text_mask[int(self.text[episode])],
            main_present=torch.ones(1, dtype=torch.bool), wrist_present=torch.ones(1, dtype=torch.bool),
            memory_age=torch.tensor(t - earlier, dtype=torch.long),
            edge_pixels_main=self._view(episode, 'edge_main', t),
            edge_pixels_wrist=self._view(episode, 'edge_wrist', t),
            edge_future_pixels_main=self._view(episode, 'edge_main', future),
            edge_future_pixels_wrist=self._view(episode, 'edge_wrist', future),
            rgb_memory_pixels_main=self._view(episode, 'rgb_main', earlier),
            rgb_pixels_main=self._view(episode, 'rgb_main', t),
            rgb_future_pixels_main=self._view(episode, 'rgb_main', future))
        if self.memory_edge:
            sample['edge_memory_pixels_main'] = self._view(episode, 'edge_main', earlier)
        return sample

    @staticmethod
    def collator():
        def collate(batch):
            out = {key: torch.stack([sample[key] for sample in batch]) for key in batch[0]}
            out['text_embeds'] = out['text_embeds'].float()
            return out
        return collate


class CalvinFrameEncoder(OnlineEdgeEncoder):
    """OnlineEdgeEncoder for uint8 [N,3,224,224] views: the image normalization of the DINOv3 processor (rescale by
    1/255, ImageNet mean / std; the resize is the identity at 224) runs on the GPU instead of in the workers."""

    def __init__(self, visual_encoder_config, *, device, chunk_size=128):
        super().__init__(visual_encoder_config, device=device, chunk_size=chunk_size)
        processor = self.encoder.image_processor
        size = processor.size
        side = {int(size[k]) for k in ('height', 'width') if k in size} if hasattr(size, 'keys') else set()
        if side != {VIEW_SIZE}:
            raise ValueError(f'Unexpected DINOv3 processor size {size}.')
        self.mean = torch.tensor(processor.image_mean, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(processor.image_std, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def normalize(self, views):
        return (views.to(self.device, non_blocking=True).float() / 255.0 - self.mean) / self.std

    @torch.no_grad()
    def encode_pixels(self, pixels):
        if pixels.dtype != torch.uint8 or pixels.ndim != 4 or tuple(pixels.shape[1:]) != (3, VIEW_SIZE, VIEW_SIZE):
            raise ValueError(f'Expected uint8 views [N,3,224,224], got {pixels.dtype} {tuple(pixels.shape)}.')
        with torch.autocast(device_type=self.device.type, enabled=False):
            return torch.cat([super(CalvinFrameEncoder, self).encode_pixels(self.normalize(chunk))
                              for chunk in pixels.split(self.chunk_size)])
