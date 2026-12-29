"""Run the policy on recorded frames (assets/selftest.npz) and compare with the recorded targets. No robot needed.

    python deploy/selftest.py [--fast] [--denoise 10] [--device cuda] [--calls 3]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deploy.real_policy import RealPolicy  # noqa: E402

LIMIT_RAD = 0.03  # mean joint error; about 0.005 is expected, holding still gives about 0.1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint'); p.add_argument('--device', default='cuda'); p.add_argument('--fast', action='store_true')
    p.add_argument('--denoise', type=int); p.add_argument('--calls', type=int, default=3); p.add_argument('--save')
    a = p.parse_args()
    data = np.load(ROOT / 'assets/selftest.npz')
    policy = RealPolicy(a.checkpoint, device=a.device, fast=a.fast, num_inference_steps=a.denoise)
    if a.fast:
        policy.warm_up()
    policy.reset()
    outputs, errors, hold = [], [], []
    for k in range(min(a.calls, len(data['state']))):
        start = time.perf_counter()
        out = policy.act(data['rgb_fixed'][k], data['rgb_wrist'][k], data['state'][k])
        ms = 1000 * (time.perf_counter() - start)
        target = data['targets'][k][:len(out)]
        outputs.append(out); errors.append(np.abs(out - target)[:, :6].mean())
        hold.append(np.abs(data['state'][k] - target)[:, :6].mean())
        print(f'call {k}: {ms:.0f} ms, mean joint error {errors[-1]:.4f} rad (holding still: {hold[-1]:.4f})', flush=True)
    if a.save:
        np.save(a.save, np.stack(outputs))
    if not np.isfinite(outputs).all() or np.mean(errors) > LIMIT_RAD:
        sys.exit('FAILED: the outputs do not match the recordings. Do not run this on the robot.')
    print('OK')


if __name__ == '__main__':
    main()
