"""Versioned, checkpoint-bound posterior-mean targets for DINO Stage 2."""
import hashlib
import json
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path

import torch

from .dataset import MiniWAMPreextractedDataset

PRISM_KEYS = ('prism_main', 'prism_wrist', 'prism_kl_main', 'prism_kl_wrist')


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def cache_identity(checkpoint, runtime_protocol):
    return {'schema': 1, 'checkpoint_sha256': file_sha256(Path(checkpoint) / 'model.safetensors'),
            'runtime_protocol': asdict(runtime_protocol), 'target': 'posterior_mean',
            'compute': 'fp32_parameters_bf16_autocast', 'storage': 'bfloat16'}


class PrismCachedDataset(MiniWAMPreextractedDataset):
    """Load current DINO only; never materialize future windows during Stage 2."""

    def __init__(self, *, prism_root, checkpoint, **kwargs):
        super().__init__(**kwargs)
        if self.visual_encoder_type != 'dinov3':
            raise ValueError('PRISM cache currently supports DINO features only.')
        self.prism_root = Path(prism_root)
        manifest = json.loads((self.prism_root / 'manifest.json').read_text())
        expected = cache_identity(checkpoint, self.runtime_protocol)
        if manifest['identity'] != expected:
            raise ValueError('PRISM cache checkpoint/protocol identity mismatch.')
        self._mapped = OrderedDict()
        for ep_idx, ep_dir in enumerate(self.episode_dirs):
            cache_dir = self.prism_root / ep_dir.parent.name / ep_dir.name
            source = self.episode_metadata(ep_idx)
            meta = json.loads((cache_dir / 'metadata.json').read_text())
            if (meta['source_metadata_sha256'] != file_sha256(ep_dir / 'metadata.json')
                    or meta['identity'] != expected
                    or meta['frames'] != source['num_raw_frames']):
                raise ValueError(f'Stale/incompatible PRISM cache: {cache_dir}')
            if not (cache_dir / 'prism.pt').is_file():
                raise FileNotFoundError(cache_dir / 'prism.pt')

    def _load_mapped(self, path):
        key = str(path)
        if key not in self._mapped:
            self._mapped[key] = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
            if len(self._mapped) > 32:
                self._mapped.popitem(last=False)
        self._mapped.move_to_end(key)
        return self._mapped[key]

    def load_visual_sample(self, idx):
        _, ep_idx, frame_idx = self._resolve_sample_index(idx)
        ep_dir = self.episode_dirs[ep_idx]
        dino = self._load_mapped(ep_dir / 'dino_features.pt')
        prism = self._load_mapped(self.prism_root / ep_dir.parent.name / ep_dir.name / 'prism.pt')
        result = {}
        for role, count in [('main', self.num_main_slots), ('wrist', self.num_wrist_slots)]:
            current = dino[f'dino_{role}'][frame_idx]
            if current.shape[0] != count:
                raise ValueError('Cached LIBERO requires fixed camera slots.')
            result[f'z_t_{role}'] = current
            # Empty placeholders preserve the original sample contract without future I/O.
            result[f'z_fwd_{role}'] = current.new_empty((count, 0, *current.shape[1:]))
            result[f'{role}_present'] = dino[f'{role}_present'][frame_idx].bool()
            result[f'prism_{role}'] = prism[f'prism_{role}'][frame_idx]
            result[f'prism_kl_{role}'] = prism[f'prism_kl_{role}'][frame_idx]
        return result
