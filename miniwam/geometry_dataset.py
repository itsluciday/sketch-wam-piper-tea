"""Add current Edge and optional causal Depth to the existing immutable Edge cache."""
import ctypes
import json
from pathlib import Path
import torch
from .dataset import MiniWAMPreextractedDataset
from .models.memory import memory_frame


class ExplicitGeometryDataset(MiniWAMPreextractedDataset):
    def __init__(self, *, geometry_config, **kwargs):
        self.geometry_config = dict(geometry_config)
        self.geometry_root = Path(geometry_config['cache_root'])
        self.with_depth = geometry_config['modalities'] == 'edge_depth'
        # Optional hybrid: the wrist camera stays RGB (current input and future target).
        self.wrist_rgb = geometry_config.get('wrist_modality', 'edge') == 'rgb'
        if self.wrist_rgb and self.with_depth:
            raise ValueError('wrist_modality=rgb is only defined for Edge geometry.')
        self.rgb_future_root = Path(geometry_config['rgb_future_cache_root']) if self.wrist_rgb else None
        # Optional external per-patch token scores (e.g. texture-aware), one [T,196] per camera.
        self.token_score_root = (Path(geometry_config['token_score_root'])
                                 if geometry_config.get('token_score_root') else None)
        super().__init__(**kwargs)
        for ep in self.episode_dirs:
            directory = self.geometry_root / ep.parent.name / ep.name
            meta = json.loads((directory / 'manifest.json').read_text())
            for key in ('ldc_source_sha256', 'ldc_weight_sha256', 'vae_sha256'):
                if meta['identity'][key] != geometry_config[key]:
                    raise ValueError(f'Geometry identity mismatch {key}: {directory}')
            if self.with_depth:
                for key in ('depth_weight_sha256', 'depth_source_commit', 'depth_protocol', 'depth_input_size', 'depth_max_meters'):
                    if meta['identity'][key] != geometry_config[key]:
                        raise ValueError(f'Depth identity mismatch {key}: {directory}')
                if not meta.get('depth_complete'):
                    raise ValueError(f'Incomplete depth cache: {directory}')
            if not meta.get('edge_complete'):
                raise ValueError(f'Incomplete current Edge cache: {directory}')

    def load_visual_sample(self, idx):
        sample = super().load_visual_sample(idx)
        _, ep_idx, frame_idx = self._resolve_sample_index(idx)
        ep = self.episode_dirs[ep_idx]
        directory = self.geometry_root / ep.parent.name / ep.name
        edge = self._cached_file(directory / 'edge_current.pt')
        depth = self._cached_file(directory / 'depth_latent.pt') if self.with_depth else None
        rgb_future = (self._cached_file(self.rgb_future_root / ep.parent.name / ep.name / 'vae_latent.pt')
                      if self.wrist_rgb else None)
        for role, slots in (('main', self.num_main_slots), ('wrist', self.num_wrist_slots)):
            sample[f'z_rgb_{role}'] = sample[f'z_t_{role}']
            current = edge[f'z_t_{role}'][frame_idx]
            future = sample[f'z_fwd_{role}'][:current.shape[0]]
            if role == 'wrist' and self.wrist_rgb:
                current = sample['z_rgb_wrist'][:current.shape[0]]
                future = self.select_future_latents(
                    rgb_future['z_fwd_wrist'][frame_idx, :, :, :self.num_future_frames])
            if depth is not None:
                current = torch.cat((current, depth[f'z_t_{role}'][frame_idx]), dim=1)
                future = torch.cat((future, self.select_future_latents(depth[f'z_fwd_{role}'][frame_idx, :, :, :self.num_future_frames])), dim=1)
            current, future, present = self._pad_role_slots(current, future,
                sample[f'{role}_present'][:current.shape[0]], slots, role, ep)
            if self.token_score_root is not None:
                scores = self._cached_file(self.token_score_root / ep.parent.name / ep.name / 'token_scores.pt')
                score = scores[role][frame_idx].float()[None]
                sample[f'token_score_{role}'] = torch.cat(
                    (score, score.new_zeros(present.shape[0] - 1, score.shape[-1])), dim=0)
            sample.update({f'z_t_{role}': current, f'z_fwd_{role}': future, f'{role}_present': present})
        return sample


_LIBC = ctypes.CDLL(None, use_errno=True)
_PAGE = 4096
MADV_RANDOM, MADV_WILLNEED = 1, 3


def advise_mapped(tensor, advice):
    """madvise() the pages that hold a tensor of a memory-mapped cache file."""
    start = tensor.data_ptr()
    low = start // _PAGE * _PAGE
    if _LIBC.madvise(ctypes.c_void_p(low), ctypes.c_size_t(start + tensor.numel() * tensor.element_size() - low), advice):
        raise OSError(ctypes.get_errno(), 'madvise failed')


class EdgeDinoDataset(MiniWAMPreextractedDataset):
    """Edge-DINO: `features_root` holds DINOv3 features of LDC edge maps (current tokens and future target).

    Adds the DINOv3 features of the current RGB frame as cross-attention context (`z_rgb_*`, [V,N,D])
    and the per-patch Edge occupancy that ranks tokens for token_keep (`token_score_*`, [V,N]).

    The two DINOv3 caches together exceed the page cache, so most feature reads hit the network file
    system: six 0.3 MB grids per sample. Samples are therefore views into the mapped files, and
    `__getitems__` asks the kernel for every grid of a batch at once before the collator copies them,
    so the waits overlap instead of adding up. MADV_RANDOM keeps each read to the pages requested.

    With explicit_geometry.memory (content memory, miniwam/models/memory.py; the LIBERO counterpart of
    RoboTwinEdgeDinoOnlineDataset, MiniWAM_libmem 2026-12-18) there is no RGB context. The sample carries instead,
    for the main camera only (RGB frames from data.online_rgb, encoded by OnlineRGBEncoder):
      rgb_memory_pixels_main  RGB of an earlier frame m of the episode -> z_mem_main      memory tokens (only RGB input)
      rgb_pixels_main         RGB of frame t                           -> z_rgb_main      target of the recall loss
      rgb_future_pixels_main  RGB of the future frame                  -> z_rgb_fwd_main  target of the carry loss
      z_mem_edge_main         cached edge features of frame m (memory.edge: true), read from the Edge cache
      memory_age              t - m (models.memory.memory_frame draws m)
    The future frame is the one of the cached edge target: frame min(t + 1 + k, T - 1), k the single
    model.native_future_latent_indices entry.
    """
    FEATURE_KEYS = ('z_t_main', 'z_fwd_main', 'z_t_wrist', 'z_fwd_wrist', 'z_rgb_main', 'z_rgb_wrist',
                    'z_mem_edge_main')

    def __init__(self, *, geometry_config, online_rgb=None, **kwargs):
        # token_features=rgb (RGB control): the video tokens and the future target are the DINOv3 features
        # of the RGB frames instead of the edge maps; both frames are encoded online (rgb_*pixels_*).
        self.token_features = geometry_config.get('token_features', 'edge')
        if self.token_features not in ('edge', 'rgb'):
            raise ValueError(f"explicit_geometry.token_features must be 'edge' or 'rgb', got {self.token_features!r}")
        if self.token_features == 'rgb' and not online_rgb:
            raise ValueError('token_features=rgb needs data.online_rgb (RGB frames encoded online).')
        # Content memory: see the class docstring. The current RGB frame is a training target, never an input.
        memory = geometry_config.get('memory')
        self.memory = None
        if memory is not None:
            if self.token_features != 'edge' or geometry_config.get('binding') is not None:
                raise ValueError('explicit_geometry.memory requires token_features=edge and no binding.')
            if not online_rgb:
                raise ValueError('explicit_geometry.memory needs data.online_rgb (RGB frames of the memory, the '
                                 'current and the future step are encoded online).')
            self.memory = (float(memory.get('first_prob', 0.25)), int(memory.get('min_age', 16)))
        self.memory_edge = memory is not None and bool(memory.get('edge', False))
        self.online_rgb = None
        if online_rgb:
            from .online_rgb_data import OnlineRGBFrameStore
            self.online_rgb = OnlineRGBFrameStore(online_rgb['root'])
        self.rgb_root = Path(geometry_config['rgb_feature_root'])
        self.token_score_root = (Path(geometry_config['token_score_root'])
                                 if geometry_config.get('token_score_root') else None)
        super().__init__(**kwargs)
        if self.visual_encoder_type != 'dinov3':
            raise ValueError('EdgeDinoDataset requires DINOv3 features.')
        if self.online_rgb is not None:
            self.online_rgb.validate_episodes(self.episode_dirs)
        if self.memory is not None:
            subset = self.future_latent_indices
            if subset is None or len(subset) != 1:
                raise ValueError('explicit_geometry.memory supports exactly one native future frame '
                                 '(native_future_latent_indices).')
            if self.num_main_slots != 1:
                raise ValueError('The content memory supports one main camera slot.')

    def _memory_sample(self, sample, ep, frame_idx):
        """The content-memory groups of one sample (class docstring); the wrist camera gets no RGB."""
        edge = self._cached_file(ep / 'dino_features.pt')
        total = edge['dino_main'].shape[0]
        future_idx = min(frame_idx + 1 + int(self.future_latent_indices[0]), total - 1)
        u_first, u_age = torch.rand(2).tolist()
        memory_idx = memory_frame(frame_idx, *self.memory, u_first, u_age)
        for key, index in (('rgb_memory_pixels_main', memory_idx), ('rgb_pixels_main', frame_idx),
                           ('rgb_future_pixels_main', future_idx)):
            sample[key] = self.online_rgb.load_frame(ep, index, 'main').unsqueeze(0)
        if self.memory_edge:
            features = edge['dino_main'][memory_idx]
            if tuple(features.shape) != tuple(sample['z_t_main'].shape):
                raise ValueError(f'Edge features of the memory frame {tuple(features.shape)} do not match the '
                                 f'current frame {tuple(sample["z_t_main"].shape)}: {ep}')
            sample['z_mem_edge_main'] = features
        sample['memory_age'] = torch.tensor(frame_idx - memory_idx, dtype=torch.long)

    def load_visual_sample(self, idx):
        sample = super().load_visual_sample(idx)
        _, ep_idx, frame_idx = self._resolve_sample_index(idx)
        ep = self.episode_dirs[ep_idx]
        online = getattr(self, 'online_rgb', None)
        memory = getattr(self, 'memory', None) is not None
        if memory:
            self._memory_sample(sample, ep, frame_idx)
        rgb = None
        if online is None:
            rgb = self._cached_file(self.rgb_root / ep.parent.name / ep.name / 'dino_features.pt')
            self._advise_random(rgb)
        self._advise_random(self._cached_file(ep / 'dino_features.pt'))
        scores = (self._cached_file(self.token_score_root / ep.parent.name / ep.name / 'token_scores.pt')
                  if self.token_score_root is not None else None)
        future_idx = None
        if getattr(self, 'token_features', 'edge') == 'rgb':
            # Same target frame as the cached edge future: frame t+1+index, clamped to the episode end.
            subset = self.future_latent_indices
            if subset is None or len(subset) != 1:
                raise ValueError('token_features=rgb supports exactly one native future frame.')
            total = self._cached_file(ep / 'dino_features.pt')['dino_main'].shape[0]
            future_idx = min(frame_idx + 1 + int(subset[0]), total - 1)
        for role in ('main', 'wrist'):
            slots, shape = sample[f'z_t_{role}'].shape[0], sample[f'z_t_{role}'].shape[1:]
            if memory:
                key = None                      # no RGB context: the memory groups are set by _memory_sample
            elif online is None:
                current = rgb[f'dino_{role}'][frame_idx]
                if current.shape[1:] != shape or current.shape[0] > slots:
                    raise ValueError(f'RGB DINOv3 features {tuple(current.shape)} do not match Edge {(slots, *shape)}: {ep}')
                key = f'z_rgb_{role}'
            else:
                current = online.load_frame(ep, frame_idx, role).unsqueeze(0)
                key = f'rgb_pixels_{role}'
            if key is not None:
                if current.shape[0] < slots:
                    current = torch.cat((current, current.new_zeros(slots - current.shape[0], *current.shape[1:])))
                sample[key] = current
            if future_idx is not None:
                future = online.load_frame(ep, future_idx, role).unsqueeze(0)
                if future.shape[0] < slots:
                    future = torch.cat((future, future.new_zeros(slots - future.shape[0], *future.shape[1:])))
                sample[f'rgb_future_pixels_{role}'] = future
            if scores is not None:
                score = scores[role][frame_idx].float()[None]
                if score.shape[-1] != shape[0]:
                    raise ValueError(f'Token scores {tuple(score.shape)} do not match {shape[0]} patches: {ep}')
                sample[f'token_score_{role}'] = torch.cat((score, score.new_zeros(slots - 1, score.shape[-1])))
        return sample

    def _advise_random(self, data):
        """Once per mapped file: no readahead around page faults (the default pulls in 8 MB per read)."""
        seen = self.__dict__.setdefault('_advised', {})
        if seen.get(id(data)) is not data:
            for value in data.values():
                advise_mapped(value, MADV_RANDOM)
            if len(seen) > 4 * max(self.mmap_cache_size, 1):
                seen.clear()
            seen[id(data)] = data

    def __getitems__(self, indices):
        samples = [self[index] for index in indices]
        for sample in samples:
            for key in self.FEATURE_KEYS:
                if key in sample and sample[key].numel():
                    advise_mapped(sample[key], MADV_WILLNEED)
        return samples
