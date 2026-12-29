"""Random access to lossless RGB frames for frozen online DINO encoding."""
from collections import OrderedDict
import json
import os
from pathlib import Path

import cv2
import numpy as np


def preprocess_rgb_frames(frames, processor, resolution=(224, 224)):
    """Match the RGB feature extraction path, including its FP32 resize."""
    import torch
    import torch.nn.functional as F

    frames = torch.as_tensor(frames)
    if frames.ndim != 4 or frames.shape[1] != 3 or frames.dtype != torch.uint8:
        raise ValueError('Expected uint8 RGB [B,3,H,W].')
    values = frames.float().div(255.0)
    values = F.interpolate(values, size=tuple(resolution), mode='bilinear', align_corners=False)
    values = values.mul(2).sub(1)
    # Match DINOv3FrameEncoder.preprocess rather than simplifying roundoff away.
    if values.min().item() < 0:
        values = (values + 1.0) / 2.0
    values = values.clamp(0, 1)
    return processor(images=list(values), return_tensors='pt', do_rescale=False)['pixel_values']


class OnlineRGBFrames:
    """Read one lossless frame from an episode's packed PNG file.

    Each role has a byte stream and int64 offsets. Only a bounded number of file
    descriptors are kept in each DataLoader process; feature caches are untouched.
    """
    def __init__(self, root, processor=None, max_open=4096):
        self.root = Path(root)
        self.processor = processor
        self.max_open = max_open
        self._files = OrderedDict()
        self._metadata = {}
        self._sources = {}
        self._indices = {}

    def __getstate__(self):
        state = dict(self.__dict__)
        state['_files'] = OrderedDict()
        return state

    def _episode(self, episode):
        episode = Path(episode)
        return self.root / episode.parent.name / episode.name

    def load(self, episode, frame_idx, role):
        path = self._episode(episode)
        if role not in ('main', 'wrist'):
            raise ValueError(f'Unknown camera role {role!r}.')
        key = str(path / role)
        entry = self._files.pop(key, None)
        if entry is None:
            meta = self._metadata.get(str(path))
            if meta is None:
                meta = json.loads((path / 'metadata.json').read_text())
                source_path = self._sources.get(str(path), Path(episode))
                source = json.loads((source_path / 'metadata.json').read_text())
                if (meta['format'] != 'png_pack_v1'
                        or meta['num_raw_frames'] != source['num_raw_frames']
                        or meta['per_view_resolution'] != source['per_view_resolution']):
                    raise ValueError(f'RGB pack does not match source episode: {path}')
                for field in ('model_id', 'revision', 'resolved_revision'):
                    if meta['dinov3'].get(field) != source['dinov3'].get(field):
                        raise ValueError(f'RGB pack DINO {field} mismatch: {path}')
                self._metadata[str(path)] = meta
            fd = os.open(path / f'{role}.pngpack', os.O_RDONLY)
            try:
                offsets = self._indices.get(key)
                if offsets is None:
                    offsets = np.load(path / f'{role}.offsets.npy', allow_pickle=False)
                    if (offsets.shape != (meta['num_raw_frames'] + 1,)
                            or offsets[0] != 0 or np.any(np.diff(offsets) <= 0)
                            or offsets[-1] != os.fstat(fd).st_size):
                        raise ValueError(f'Incomplete RGB frame pack: {path}/{role}')
                    self._indices[key] = offsets
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
            except Exception:
                os.close(fd)
                raise
            entry = (fd, offsets)
        self._files[key] = entry
        while len(self._files) > self.max_open:
            _, (old_fd, _) = self._files.popitem(last=False)
            os.close(old_fd)
        fd, offsets = entry
        if not 0 <= frame_idx < len(offsets) - 1:
            raise IndexError(f'RGB frame {frame_idx} outside {path}')
        start, end = map(int, offsets[frame_idx:frame_idx + 2])
        data = os.pread(fd, end - start, start)
        # Random RGB frames are consumed once; keep RAM available for Edge features.
        os.posix_fadvise(fd, start, end - start, os.POSIX_FADV_DONTNEED)
        if len(data) != end - start:
            raise OSError(f'Short RGB frame read: {path}, frame {frame_idx}, {role}')
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f'Invalid PNG frame: {path}, frame {frame_idx}, {role}')
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).copy()

    def load_pixels(self, episode, frame_idx, role):
        frame = self.load(episode, frame_idx, role)
        if self.processor is None:
            from transformers import AutoImageProcessor
            config = self._metadata[str(self._episode(episode))]['dinov3']
            self.processor = AutoImageProcessor.from_pretrained(
                config['model_id'], revision=config['revision'], local_files_only=True)
        resolution = self._metadata[str(self._episode(episode))]['per_view_resolution']
        return preprocess_rgb_frames(frame[None], self.processor, resolution)

    def load_frame(self, episode, frame_idx, role):
        """Return one normalized DINO pixel tensor [3,224,224] in FP32."""
        return self.load_pixels(episode, frame_idx, role)[0]

    def validate_episodes(self, episodes):
        """Check the atomic completion manifest; validate individual packs on use."""
        episodes = list(episodes)
        manifest_path = self.root / 'manifest.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if (manifest.get('format') != 'png_pack_v1'
                    or int(manifest.get('episodes', 0)) < len(episodes)):
                raise ValueError(f'RGB preparation manifest does not cover this dataset: {self.root}')
        elif len(episodes) > 4:
            raise ValueError(f'RGB preparation is incomplete: missing {manifest_path}')
        for episode in episodes:
            self._sources[str(self._episode(episode))] = Path(episode)

    def close(self):
        for fd, _ in self._files.values():
            os.close(fd)
        self._files.clear()

    def __del__(self):
        self.close()


OnlineRGBFrameStore = OnlineRGBFrames
