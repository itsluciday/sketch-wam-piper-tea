"""Frozen, causal geometry extraction shared by offline caching and online control."""
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

STREAM_FIELDS = ('transform', 'frame_id_list', 'frame_cache_list', 'id', 'frame_height', 'frame_width')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def gray_to_vae(values, device, dtype):
    # Store the same fp16 probability/depth-normalization boundary in cache and online.
    x = torch.as_tensor(values).to(dtype=torch.float16).float()
    if x.ndim == 2:
        x = x[None]
    x = F.interpolate(x[:, None].expand(-1, 3, -1, -1), (224, 224),
                      mode='bilinear', align_corners=False)
    return (x * 2 - 1).to(device=device, dtype=dtype)


def texture_aware_patch_scores(soft, thr=0.25, win=13, max_density=0.38, band=0.08, grid=14):
    """Per-patch Edge score that favors contours over dense texture.

    soft: [N,H,W] LDC probabilities (the same FP16 maps that feed the VAE).
    Edge pixels whose local (win x win) edge-pixel fraction exceeds max_density are
    faded out linearly over `band`; the remaining edge mass is averaged per patch of
    the 224x224 VAE input grid. Returns [N, grid*grid] float32. Shared by the training
    cache and online evaluation so both use identical scores.
    """
    x = torch.as_tensor(soft).to(dtype=torch.float16).float()
    if x.ndim == 2:
        x = x[None]
    edge = (x > thr).float()[:, None]
    pad = win // 2
    density = F.avg_pool2d(F.pad(edge, (pad, pad, pad, pad), mode='reflect'), win, 1)
    weight = ((max_density + band - density) / band).clamp(0, 1)
    contour = F.interpolate(x[:, None] * weight, (224, 224), mode='bilinear', align_corners=False)
    return F.avg_pool2d(contour, 224 // grid).flatten(1)


def edge_patch_occupancy(soft, grid=14):
    """Mean LDC edge probability per patch of the 224x224 encoder input: [N,H,W] -> [N, grid*grid] float32.

    Ranks tokens for token_keep.score=external; shared by the training cache and online evaluation.
    """
    x = torch.as_tensor(soft).to(dtype=torch.float16).float()
    if x.ndim == 2:
        x = x[None]
    x = F.interpolate(x[:, None], (224, 224), mode='bilinear', align_corners=False)
    return F.avg_pool2d(x, 224 // grid).flatten(1)


def normalize_metric_depth(depth, maximum=20.):
    """Fixed physical range, shared across cameras, frames and train/evaluation."""
    if not np.isfinite(depth).all():
        raise ValueError('Non-finite predicted metric depth')
    return (np.log1p(np.clip(depth, 0, maximum)) / math.log1p(maximum)).astype(np.float16)


def sharpen_if_blurred(frames, roles=None):
    """Default-off test switch: MINIWAM_EDGE_DEBLUR="threshold,sigma,amount[,role]".

    With a role (e.g. "main") only frames of that camera are considered.

    A frame whose Laplacian variance is below the threshold is treated as blurred and gets an unsharp mask
    before edge extraction; sharp frames pass through unchanged. Returns (frames, number sharpened).
    """
    spec = os.environ.get('MINIWAM_EDGE_DEBLUR')
    if not spec:
        return frames, 0
    fields = spec.split(',')
    threshold, sigma, amount = (float(x) for x in fields[:3])
    only = fields[3] if len(fields) > 3 else None
    if only is not None and roles is None:
        raise ValueError('MINIWAM_EDGE_DEBLUR names a camera role but the caller gave no roles')
    out, count = [], 0
    for i, rgb in enumerate(frames):
        rgb = np.ascontiguousarray(rgb)
        if only is not None and roles[i] != only:
            out.append(rgb)
            continue
        if cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_32F).var() < threshold:
            blur = cv2.GaussianBlur(rgb, (0, 0), sigma).astype(np.float32)
            rgb = np.clip(rgb.astype(np.float32) * (1 + amount) - blur * amount, 0, 255).astype(np.uint8)
            count += 1
        out.append(rgb)
    return out, count


class ExplicitGeometryExtractor:
    def __init__(self, config, device='cuda'):
        self.config = dict(config)
        self.device = str(device)
        self.depth = None
        self.ldc = None
        self.reset()

    def reset(self):
        self.states = {}
        self.last_depth = {}
        self.timings = {'depth_seconds': 0., 'edge_seconds': 0., 'depth_frames': 0, 'edge_frames': 0}

    def _load_edge(self):
        source, weight = Path(self.config['ldc_source']), Path(self.config['ldc_weight'])
        for path, key in ((source, 'ldc_source_sha256'), (weight, 'ldc_weight_sha256')):
            if sha256(path) != self.config[key]:
                raise ValueError(f'LDC identity mismatch: {path}')
        spec = importlib.util.spec_from_file_location('miniwam_explicit_ldc', source)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        self.ldc = module.LDC().float().eval().requires_grad_(False).to(self.device)
        self.ldc.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True), strict=True)

    def _load_depth(self):
        weight = Path(self.config['depth_weight'])
        if sha256(weight) != self.config['depth_weight_sha256']:
            raise ValueError('Depth checkpoint identity mismatch')
        if self.config.get('depth_model', 'metric_vda_base') == 'metric_dav2_small':
            sys.path.insert(0, str(Path(self.config['depth_source']) / 'metric_depth'))
            from depth_anything_v2.dpt import DepthAnythingV2
            self.depth = DepthAnythingV2(encoder='vits', features=64,
                out_channels=[48, 96, 192, 384], max_depth=20.)
        else:
            sys.path.insert(0, str(self.config['depth_source']))
            from video_depth_anything.video_depth_stream import VideoDepthAnything
            small = self.config.get('depth_model') == 'metric_vda_small'
            self.depth = VideoDepthAnything(encoder='vits' if small else 'vitb',
                features=64 if small else 128,
                out_channels=[48, 96, 192, 384] if small else [96, 192, 384, 768])
        self.depth.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True), strict=True)
        self.depth = self.depth.to(self.device).eval().requires_grad_(False)

    @torch.no_grad()
    def edges(self, frames, roles=None):
        if self.ldc is None:
            self._load_edge()
        start = time.perf_counter()
        frames, sharpened = sharpen_if_blurred(frames, roles)
        self.timings['sharpened_frames'] = self.timings.get('sharpened_frames', 0) + sharpened
        mean = np.array([103.939, 116.779, 123.68], dtype=np.float32)
        batch = np.stack([(cv2.resize(rgb[:, :, ::-1], (512, 512)).astype(np.float32)-mean).transpose(2,0,1)
                          for rgb in frames])
        prob = self.ldc(torch.from_numpy(batch).to(self.device))[-1].sigmoid().float().cpu().numpy()[:, 0]
        result = np.stack([cv2.resize(p, (rgb.shape[1], rgb.shape[0])) for p, rgb in zip(prob, frames)]).astype(np.float16)
        if not np.isfinite(result).all():
            raise ValueError('Non-finite LDC probabilities')
        self.timings['edge_seconds'] += time.perf_counter() - start
        self.timings['edge_frames'] += len(frames)
        return result

    @torch.no_grad()
    def edges_gpu(self, frames, roles=None):
        """edges() with the result left on the GPU: [N,H,W] float32 holding the same FP16 values.

        The 512x512 uint8 resize stays in OpenCV (bit-identical to edges() and the training caches); the
        BGR mean, LDC, sigmoid and the resize back run on the GPU, which removes the device->host copy and
        the second OpenCV pass.
        """
        if self.ldc is None:
            self._load_edge()
        start = time.perf_counter()
        frames, sharpened = sharpen_if_blurred(frames, roles)
        self.timings['sharpened_frames'] = self.timings.get('sharpened_frames', 0) + sharpened
        shapes = {rgb.shape[:2] for rgb in frames}
        if len(shapes) != 1:
            raise ValueError('edges_gpu needs equal frame sizes')
        height, width = next(iter(shapes))
        batch = torch.from_numpy(np.stack([cv2.resize(np.ascontiguousarray(rgb[:, :, ::-1]), (512, 512)) for rgb in frames]))
        mean = torch.tensor([103.939, 116.779, 123.68], device=self.device).view(1, 3, 1, 1)
        x = batch.to(self.device, non_blocking=True).permute(0, 3, 1, 2).float() - mean
        prob = self.ldc(x)[-1].sigmoid().float()
        result = F.interpolate(prob, (height, width), mode='bilinear', align_corners=False)[:, 0]
        result = result.half().float()
        self.timings['edge_seconds'] += time.perf_counter() - start
        self.timings['edge_frames'] += len(frames)
        return result

    @property
    def requires_every_observation(self):
        return self.config['modalities'] == 'edge_depth' and self.config.get('depth_model') != 'metric_dav2_small'

    @torch.no_grad()
    def observe_depth(self, images):
        if self.config['modalities'] != 'edge_depth':
            return {}
        if self.depth is None:
            self._load_depth()
        start = time.perf_counter()
        if self.config.get('depth_model') == 'metric_dav2_small':
            tensors = [self.depth.image2tensor(np.ascontiguousarray(rgb[:, :, ::-1]),
                       self.config.get('depth_input_size', 518))[0] for rgb in images.values()]
            with torch.autocast('cuda', dtype=torch.float16):
                output = self.depth(torch.cat(tensors).to(self.device))
            shapes = {rgb.shape[:2] for rgb in images.values()}
            if len(shapes) != 1:
                raise ValueError('Batched current depth requires equal camera resolutions')
            output = F.interpolate(output[:, None].float(), next(iter(shapes)),
                                   mode='bilinear', align_corners=True)[:, 0].cpu().numpy()
            self.last_depth = {role: normalize_metric_depth(value, self.config.get('depth_max_meters', 20.))
                               for role, value in zip(images, output)}
            self.timings['depth_seconds'] += time.perf_counter() - start
            self.timings['depth_frames'] += len(images)
            return self.last_depth
        for role, rgb in images.items():
            state = self.states.get(role, dict(transform=None, frame_id_list=[], frame_cache_list=[], id=-1))
            for name in STREAM_FIELDS:
                if name in state:
                    setattr(self.depth, name, state[name])
            raw = self.depth.infer_video_depth_one(np.ascontiguousarray(rgb),
                input_size=self.config.get('depth_input_size', 518), device='cuda', fp32=False)
            self.states[role] = {key: getattr(self.depth, key) for key in STREAM_FIELDS}
            self.last_depth[role] = normalize_metric_depth(raw, self.config.get('depth_max_meters', 20.))
        self.timings['depth_seconds'] += time.perf_counter() - start
        self.timings['depth_frames'] += len(images)
        return self.last_depth

    @torch.no_grad()
    def current_latents(self, images, vae, dtype):
        roles = list(images)
        edge = self.edges([images[role] for role in roles], roles)
        self.last_edges = {role: edge[i] for i, role in enumerate(roles)}
        maps = list(edge)
        if self.config['modalities'] == 'edge_depth':
            if set(self.last_depth) != set(roles):
                raise ValueError('observe_depth must be called for every current observation first')
            maps.extend(self.last_depth[role] for role in roles)
        inputs = gray_to_vae(np.stack(maps), self.device, dtype).unsqueeze(2)
        latents = vae.single_encode(inputs, device=self.device)
        result = {}
        for i, role in enumerate(roles):
            current = latents[i:i+1]
            if self.config['modalities'] == 'edge_depth':
                current = torch.cat((current, latents[i+len(roles):i+len(roles)+1]), dim=1)
            result[role] = current.unsqueeze(1)
        return result
