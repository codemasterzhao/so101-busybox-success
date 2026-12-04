# SO-101 BusyBox success discriminator

Given the three camera videos of an SO-101 arm trying to press the green button on the BusyBox
board, this model says whether the episode succeeded and roughly when the press happened.

- **Weights:** [haibozzz/so101-busybox-success](https://huggingface.co/haibozzz/so101-busybox-success)
- **Training data:** [AutoRLBench/so101_busybox_push_green_button_rollouts_20261123](https://huggingface.co/datasets/AutoRLBench/so101_busybox_push_green_button_rollouts_20261123)
  (5,000 episodes) and [AutoRLBench/so101_busybox_push_green_button_rollouts_ood_20261125](https://huggingface.co/datasets/AutoRLBench/so101_busybox_push_green_button_rollouts_ood_20261125)
  (1,000 episodes under new board positions, policies and lighting)

## Install

```bash
pip install git+https://github.com/codemasterzhao/so101-busybox-success
```

Needs PyTorch and torchvision, PyAV (its PyPI wheels decode the AV1 videos of the datasets),
pyarrow, safetensors and huggingface_hub.

## Use

```python
from busybox_success import SuccessDiscriminator

clf = SuccessDiscriminator.from_pretrained("haibozzz/so101-busybox-success")  # uses CUDA if available

# one episode of a LeRobot v3.0 dataset: a local directory or a Hugging Face dataset id
r = clf.predict_lerobot("AutoRLBench/so101_busybox_push_green_button_rollouts_ood_20261125", episode=0)

# three video files of one episode
r = clf.predict_videos("front.mp4", "top.mp4", "wrist.mp4")

# frames you already have: {camera: uint8 array [T, H, W, 3], RGB}
r = clf.predict({"front": front, "top": top, "wrist": wrist})

print(r["success"], r["prob"], r["onset_frame"])
```

From the command line (one JSON line per episode):

```bash
python -m busybox_success --model haibozzz/so101-busybox-success \
  --lerobot AutoRLBench/so101_busybox_push_green_button_rollouts_ood_20261125 --episodes 0 1 2
```

| field | meaning |
|---|---|
| `success` | `logit > 0` (probability > 0.5) |
| `prob`, `logit` | episode score = the highest frame logit |
| `peak_frame` | frame with the highest logit |
| `onset_frame` | first scored frame with logit > 0 (`None` if none): the estimated press time |
| `frames`, `frame_logits` | the scored frames and their logits |

## What it expects

- Three views named `front`, `top` and `wrist` (`observation.images.{front,top,wrist}` in the
  datasets), with the same number of frames, at the recording's own frame rate (20 fps nominal).
- The whole episode up to its last frame. A successful episode stops right after the press, so the
  evidence sits in the last frames.
- Any resolution. Frames are resized to 416 × 240 (the 1280 × 720 sources are squeezed, not cropped)
  and JPEG-compressed at quality 90, exactly as in training.

## How it works

A time step is three frames. Each goes through one shared ResNet-50 (ImageNet initialization,
frozen batch norm); the three 2048-d features are concatenated and an MLP gives one logit. The
episode score is the highest logit over the scored frames (multiple-instance learning): every
second frame counted back from the last one, plus each of the last 16 frames. Training used the
episode labels, plus frame labels where the board logged the press (frames inside the logged
press window positive, frames well before it negative). 12 epochs on 8 GPUs, about an hour;
the released weights are the final EMA weights, not a picked checkpoint.

## Results

Threshold 0, never tuned on either split.

- **ID (in-distribution):** 250 episodes of the main 5,000-episode set, held out from training and
  stratified by collection run × outcome. Same board positions, policies and lighting as training.
- **OOD held-out:** 200 episodes of the OOD set, stratified by board position × policy × lighting ×
  outcome; the other 800 OOD episodes were trained on.

| split | episodes (success / fail) | success F1 | fail F1 | mean F1 | AUROC | press found within 5 frames |
|---|---|---|---|---|---|---|
| OOD held-out | 200 (45 / 155) | 0.864 | 0.962 | 0.913 | 0.981 | 82.5 % |
| ID | 250 (121 / 129) | 0.886 | 0.897 | 0.892 | 0.946 | 79.6 % |

"Press found" is the share of the successes whose press the board logged (40 OOD held-out, 103 ID)
with `onset_frame` within 5 frames of the first logged press frame.

### Train vs held-out (overfitting check)

Same weights and protocol, scored on an evenly spaced sample of the training episodes of the same
size as each held-out split. Numbers come from the released package, so the held-out rows can
differ from the table above by one borderline episode.

| set | split | episodes | success F1 | fail F1 | mean F1 | AUROC | successes without the light found |
|---|---|---|---|---|---|---|---|
| ID | train sample | 250 | 0.940 | 0.940 | 0.940 | 0.981 | 87 % |
| ID | held out | 250 | 0.891 | 0.901 | 0.896 | 0.946 | 61 % |
| OOD | train sample | 200 | 0.905 | 0.971 | 0.938 | 0.994 | 57 % |
| OOD | held out | 200 | 0.864 | 0.962 | 0.913 | 0.981 | 40 % |

The gap is moderate (mean F1 −0.04 on ID, −0.03 on OOD) and comes mostly from successes where the
button light never shows: on training episodes the model has partly memorized them, on new ones
it misses most of them.

## Limitations

- Checked only on real recordings of this board with these three cameras. Synthetic or generated
  video has not been tested.
- The main signal is the green button lighting up, seen almost only by the wrist camera. About
  15 % of the successes never show the light (the board did not log the press); most of the
  missed successes are of this kind.
- Episodes labelled `fail` (the board shows a press but the episode was judged a failure; 24 of
  6,000) were left out of training and evaluation.

## Reproducing the training

See [training/README.md](training/README.md). `tests/test_parity.py` checks that the package
gives the same logits as the training code.

## License

Apache-2.0
