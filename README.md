# Sketch-WAM on the real robot: "Place the tea box on the black box"

Inference package of the network trained on the real-robot recordings (Piper arm, one fixed and one wrist RealSense
camera, 10 Hz, 40 episodes, 2,203 frames). Checkpoint: step 20,000 (10,000 optimizer updates).

| Part | Where |
|---|---|
| Policy interface | `deploy/real_policy.py` |
| Network code | `miniwam/` |
| Edge detector (LDC) and its weights | fetched from its own repository by `scripts/download_ldc.sh` |
| Text features of the instruction (no UMT5 needed) | `assets/text_features.pt` |
| Config, normalization statistics, metadata | `checkpoints/ckpt_20000/` |
| **Network weights, 985 MB** | **GitHub Release `ckpt_20000`, file `model.safetensors`** (too large for git) |
| DINOv3 ViT-B/16 | Hugging Face (gated: accept the licence there first) |

## Install (Linux, NVIDIA GPU, Python 3.10)

```bash
git clone https://github.com/itsluciday/sketch-wam-piper-tea.git && cd sketch-wam-piper-tea
conda create -n sketchwam python=3.10 -y && conda activate sketchwam
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
bash scripts/download_ldc.sh
```

Network weights, run inside the repository:

```bash
curl -L -o checkpoints/ckpt_20000/model.safetensors \
    https://github.com/itsluciday/sketch-wam-piper-tea/releases/download/ckpt_20000/model.safetensors
echo "bf0f8d8738356886beb39a03304bbddd76570ec0d2de6106b0e0661ac6ba834c  checkpoints/ckpt_20000/model.safetensors" | sha256sum -c
```

DINOv3: accept the licence at https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m, then

```bash
hf auth login
hf download facebook/dinov3-vitb16-pretrain-lvd1689m --revision 5931719e67bbdb9737e363e781fb0c67687896bc \
    --local-dir pretrained/dinov3-vitb16
```

`pretrained/dinov3-vitb16` is used when it exists; otherwise the model is taken from the Hugging Face cache.

## Check before the robot moves

```bash
python deploy/selftest.py            # three calls on recorded frames, compared with the recorded targets
python deploy/selftest.py --fast     # the same with the compiled network
```

## Use

```python
from deploy.real_policy import RealPolicy

policy = RealPolicy(fast=True, num_inference_steps=10)
policy.warm_up()                                      # one to a few minutes; the robot must stand still
policy.reset()                                        # at the start of every episode
targets = policy.act(rgb_fixed, rgb_wrist, state)     # [8, 7], one row per 0.1 s; then call act() again
```

- `rgb_fixed`, `rgb_wrist`: uint8 **RGB** (not BGR) `[240, 320, 3]`, the 640x480 frame resized with `cv2.INTER_AREA`.
- `state`: `[7]`, joint_1..6 in rad and the gripper, in the units of the recordings. The recordings store the gripper
  **command** as `state[6]`, so pass the last gripper command, not the measured opening.
- `targets`: **absolute** joint_1..6 (rad) and gripper. The first row is the pose 0.1 s after `state`.
- All calls must come from one thread.

The outputs are not limited. Clip joint positions, step size and speed in the robot code, start slowly, and keep the
emergency stop within reach.

## Measured so far

| GPU | Mode | Denoising steps | ms per call |
|---|---|---|---|
| RTX A5000 | fast | 20 | 243 |
| RTX A5000 | fast | 10 | 138 |
| RTX A5000 | fast | 5 | 84 |
| RTX A5000 | uncompiled | 20 | 737 |
| RTX 5090 | uncompiled | 20 | 538 |

One call covers 0.8 s of motion. Mean open-loop joint error is 0.29 deg with 20 steps and 0.27 deg with 10 or 5. This was
measured on five **training** episodes, so it shows that the pipeline works, not that the task succeeds on the robot.

## Licences

The network code derives from [MiniWAM](https://github.com/J1dan/MiniWAM-release) (`LICENSE`, `LICENSES/`,
`THIRD_PARTY_NOTICES.md`) and is modified. The edge detector [LDC](https://github.com/xavysp/LDC) and DINOv3 are not part of
this repository; they are downloaded from their authors and keep their own terms.
