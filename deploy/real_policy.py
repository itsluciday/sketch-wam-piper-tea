"""Sketch-WAM on the real robot (Piper arm, one fixed and one wrist RealSense camera, 10 Hz).

    policy = RealPolicy()                                        # checkpoints/ckpt_20000
    policy.reset()                                               # at the start of every episode
    targets = policy.act(rgb_fixed, rgb_wrist, state)            # [replan_steps, 7], one row per 0.1 s
    rgb_*  uint8 RGB [240,320,3], the frames the recorder stores (640x480 resized with INTER_AREA; not BGR)
    state  [7] joint_1..6 (rad) and gripper, in the units of the recordings
    rows   absolute targets: joint_1..6 and gripper

RealPolicy(..., fast=True) compiles the network with CUDA graphs: same actions, several times faster per call. The first
calls take one to a few minutes (call policy.warm_up() before the robot moves), and all calls must come from one thread.

The recordings store the gripper COMMAND as state[6] (it falls to 0.002-0.021 for the same held box), so pass the last
gripper command here as well, not the measured opening. The first row is the pose one step (0.1 s) after `state`.

Offline check on recorded episodes (no robot): python deploy/real_policy.py --checkpoint <folder> --dataset <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CHECKPOINT = ROOT / 'checkpoints/ckpt_20000'
DINO = ROOT / 'pretrained/dinov3-vitb16'


class RealPolicy:
    def __init__(self, checkpoint=None, *, device='cuda', text_features=None, num_inference_steps=None, replan_steps=None, seed=42,
                 fast=False):
        import torch
        from miniwam.calvin_online import CalvinFrameEncoder
        from miniwam.checkpointing import load_policy
        from miniwam.explicit_geometry import ExplicitGeometryExtractor
        from miniwam.statistics import select_statistics
        self.torch, self.device, self.dtype = torch, torch.device(device), torch.bfloat16
        policy = load_policy(checkpoint or CHECKPOINT, device=self.device, dtype=self.dtype)
        self.model, cfg = policy.model, policy.config
        geometry = cfg['model']['explicit_geometry']
        if geometry.get('edge_quantization') != 'uint8' or self.model.memory.edge:
            raise ValueError('Expected the edge-token model with an RGB-only reference frame.')
        # The checkpoint names files of the training cluster; the extractor checks both LDC files by SHA-256.
        geometry = dict(geometry, ldc_source=str(ROOT / 'third_party/ldc/modelB4.py'),
                        ldc_weight=str(ROOT / 'third_party/ldc/16_model.pth'))
        visual = dict(cfg['model']['visual_encoder'])
        if DINO.is_dir():
            visual['model_id'] = str(DINO)
        (key,) = policy.statistics
        self.stats = select_statistics(policy.statistics, key, policy.path)
        self.horizon = int(cfg['data']['action_horizon'])
        self.replan = int(replan_steps or cfg['inference']['replan_steps'])
        self.denoise = int(num_inference_steps or cfg['inference']['num_inference_steps'])
        self.seed = int(seed)
        self.encoder = CalvinFrameEncoder(visual, device=self.device)
        self.edges = ExplicitGeometryExtractor(geometry, str(self.device))
        path = Path(text_features or ROOT / 'assets/text_features.pt')
        text = torch.load(path, map_location='cpu', weights_only=True)
        self.text = {t: (text['context'][k][None], text['mask'][k][None]) for k, t in enumerate(text['instructions'])}
        self.instruction = text['instructions'][0]
        if fast:
            self._compile()
        self.reset()

    def _compile(self):
        # infer() keeps the text output across all denoising steps, so the outputs
        # are copied out of the graph's memory before the next call overwrites them.
        torch = self.torch

        def graphed(fn):
            fn = torch.compile(fn, backend='inductor', fullgraph=False, dynamic=False, mode='reduce-overhead')

            def run(*args, **kwargs):
                torch.compiler.cudagraph_mark_step_begin()
                return torch.utils._pytree.tree_map(lambda t: t.clone() if torch.is_tensor(t) else t, fn(*args, **kwargs))
            return run
        self.model.mot.forward = graphed(self.model.mot.forward)
        self.model.context_encoder.encode_context = graphed(self.model.context_encoder.encode_context)

    def warm_up(self, calls=3):
        blank = np.zeros((240, 320, 3), np.uint8)
        for _ in range(calls):
            self.act(blank, blank, np.zeros(7, np.float32))
        self.reset()

    def reset(self):
        self.stored, self.stored_calls = None, 0

    def act(self, rgb_fixed, rgb_wrist, state, instruction=None, full_chunk=False):
        from miniwam.action_normalization import denormalize_actions
        from miniwam.calvin_online import calvin_view
        from miniwam.memory_runtime import advance_memory
        from miniwam.proprio import normalize_proprio
        from miniwam.robotwin_online import quantize_edges
        torch = self.torch
        with torch.no_grad():
            main, wrist = calvin_view(rgb_fixed), calvin_view(rgb_wrist)
            edges = quantize_edges(self.edges.edges_gpu([main, wrist]))[:, None].expand(-1, 3, -1, -1)
            rgb = torch.from_numpy(main).permute(2, 0, 1)[None].to(self.device)
            z_main, z_wrist, z_rgb = self.encoder.encode_pixels(torch.cat((edges, rgb))).split(1)
            # The reference frame is the fixed-camera frame of the previous call (of this call at the first one).
            used, self.stored, self.stored_calls = advance_memory(self.stored, self.stored_calls, 1, lambda: z_rgb.clone())
            context, mask = self.text[instruction or self.instruction]
            proprio = torch.from_numpy(normalize_proprio(np.asarray(state, np.float32), self.stats['proprio']))[None]
            present = torch.ones((1, 1), dtype=torch.bool, device=self.device)
            action = self.model.infer(
                z_t_main=z_main[:, None], main_present=present, z_t_wrist=z_wrist[:, None], wrist_present=present,
                text_embeds=context.to(self.device, self.dtype), text_mask=mask.to(self.device),
                proprio=proprio.to(self.device, self.dtype), action_horizon=self.horizon,
                num_inference_steps=self.denoise, seed=self.seed, z_mem_main=used[:, None])
        action = denormalize_actions(action.squeeze(0).float().cpu().numpy(), self.stats)
        return action if full_chunk else action[:self.replan]


def main():
    import h5py
    p = argparse.ArgumentParser(description='Open-loop check: predicted against recorded targets')
    p.add_argument('--checkpoint', default=str(CHECKPOINT)); p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--episodes', type=int, nargs='*', default=[0, 10, 20, 30, 40]); p.add_argument('--output', type=Path)
    p.add_argument('--device', default='cuda'); p.add_argument('--max_calls', type=int, default=1000)
    p.add_argument('--fast', action='store_true'); p.add_argument('--denoise', type=int)
    a = p.parse_args()
    policy, rows, seconds = RealPolicy(a.checkpoint, device=a.device, fast=a.fast, num_inference_steps=a.denoise), [], []
    if a.fast:
        policy.warm_up()
    for line in (a.dataset / 'meta/episodes.jsonl').read_text().splitlines():
        e = json.loads(line)
        if e['episode_id'] not in a.episodes:
            continue
        with h5py.File(a.dataset / e['hdf5_path'], 'r') as f:
            fixed, wrist = (f[f'observation/images/realsense_{c}'][()] for c in ('fixed', 'wrist'))
            state, action = f['observation/state'][()], f['action'][()]
        policy.reset(); errors, hold = [], []
        for t in list(range(0, len(action), policy.replan))[:a.max_calls]:
            start = time.perf_counter()
            out = policy.act(fixed[t], wrist[t], state[t], e['tasks'][0])[:len(action) - t]
            seconds.append(time.perf_counter() - start)
            errors.append(np.abs(out - action[t:t + len(out)])); hold.append(np.abs(state[t] - action[t:t + len(out)]))
        errors, hold = np.concatenate(errors), np.concatenate(hold)
        rows.append(dict(episode=e['episode_id'], frames=len(errors), joint_error_rad=float(errors[:, :6].mean()),
                         joint_error_max=float(errors[:, :6].max()), gripper_error=float(errors[:, 6].mean()),
                         hold_still_joint_rad=float(hold[:, :6].mean()), hold_still_gripper=float(hold[:, 6].mean())))
        print(json.dumps(rows[-1]), flush=True)
    result = dict(checkpoint=str(a.checkpoint), horizon=policy.horizon, replan_steps=policy.replan, denoise=policy.denoise,
                  fast=a.fast,
                  ms_per_call=1000 * float(np.median(seconds)),
                  joint_error_rad=float(np.mean([r['joint_error_rad'] for r in rows])),
                  gripper_error=float(np.mean([r['gripper_error'] for r in rows])), episodes=rows)
    if a.output:
        a.output.write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'episodes'}))


if __name__ == '__main__':
    main()
