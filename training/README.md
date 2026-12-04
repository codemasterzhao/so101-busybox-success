# Training

These are the exact scripts that produced the released weights.

1. Decode each dataset's AV1 videos into 416 × 240 JPEG packs (CPU-heavy, done once):

   ```bash
   python training/convert_frames.py --src <ID dataset dir> --dst frames_id --quality 90
   python training/convert_frames.py --src <OOD dataset dir> --dst frames_ood --quality 90
   ```

2. Build the index and the splits (ID val 250 by run × outcome; OOD held-out 200 by board
   position × policy × lighting × outcome; seed 0; `fail` episodes dropped):

   ```bash
   python training/build_index.py --id <ID dataset dir> frames_id --ood <OOD dataset dir> frames_ood --out index.jsonl
   ```

3. Train on one node with 8 GPUs (defaults are the released settings: 12 epochs, 4 episodes per
   GPU, stride 2, last 16 frames, top-1, frame supervision with weight 0.5):

   ```bash
   torchrun --standalone --nproc_per_node=8 training/train_mil.py --index index.jsonl --out runs/full
   ```

   Copying the frame packs to local disk or `/dev/shm` first and pointing `frames_root` in the
   index there keeps the GPUs fed. `training/gallery.py` writes contact sheets of episode endings
   for a visual check.

4. Export the final EMA weights for the package:

   ```bash
   python scripts/export_weights.py runs/full/final_ema.pt weights/
   ```
