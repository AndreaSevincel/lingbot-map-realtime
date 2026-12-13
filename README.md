# Live LingBot-Map: streaming 3D reconstruction from a webcam on one laptop GPU

8.9 FPS end to end, 145 ms median delay, GPU memory flat over the run: a live point cloud and camera pose from a 640×480 webcam on an RTX 5090 Laptop GPU (24 GB).

<!-- Video: in the GitHub editor, drag a 10 to 15 s MP4 of the live viewer here. -->

This branch turns [LingBot-Map](https://github.com/Robbyant/lingbot-map), an offline streaming reconstruction demo, into a live camera system, and measures what limits it on a laptop. Built for my BSc thesis (University of Pavia) during a visiting internship at HKUST.

## Results

Live, webcam, single 30 s runs, 4 camera-head iterations, 85% most confident points kept. Delay is measured from frame capture to the point cloud sent to the viewer.

| Setting | End-to-end FPS | Model step, median | Delay, median / p95 | Reserved GPU memory over the run |
|---|---|---|---|---|
| Windows 11, SDPA, window 16 | 6.34 | 149 ms | 175 / 195 ms | 14.3 GB, flat |
| Ubuntu 24.04, FlashInfer, window 16 | **8.89** | **104 ms** | **145 / 189 ms** | **9.90 to 9.93 GB** |
| Ubuntu 24.04, FlashInfer, window 64 | 6.27 | 156 ms | 196 / 253 ms | 13.55 to 13.58 GB |

Offline, the same 219-frame clip, Windows 11, SDPA:

| KV-cache window | Camera iterations | Time | FPS | Peak allocated | Peak reserved |
|---|---|---|---|---|---|
| 16 | 1 | 31.9 s | 6.9 | 9.27 GB | 9.82 GB |
| 32 | 1 | 41.1 s | 5.3 | 9.27 GB | 18.65 GB |
| 32 | 4 | 43.2 s | 5.1 | 9.27 GB | 18.65 GB |
| 32 | 4, redundant clone removed | 39.8 s | 5.5 | 9.27 GB | 18.18 GB |
| 48 | 1 | 316.1 s | 0.7 | 10.82 GB | **49.70 GB** |
| 64 | 4 | stalled | | | |

At window 48 the model used 10.8 GB while PyTorch held 49.7 GB, twice the GPU's memory, so it spilled into system RAM and ran 7.7 times slower than at window 32. On Ubuntu with FlashInfer, window 64 runs the same clip in 30.2 s (7.3 FPS) with a 13.62 GB peak.

## What limits it

**Memory is limited by fragmentation, not by use.** In the PyTorch (SDPA) attention path, each of the 24 layers copies its whole KV cache four times per frame: the new frame is appended with `torch.cat`, the window eviction concatenates again, the result is cloned, and the trajectory tokens are concatenated in front. Each copy is a block of slightly different size, so the caching allocator cannot reuse freed blocks and reserved memory grows with the window. Linux's `expandable_segments` mitigates this, but Windows does not support it. FlashInfer avoids the copies with a paged cache, which is why reserved memory stays flat on Ubuntu.

Removing the redundant clone gives 8% (43.2 to 39.8 s) with mathematically identical outputs. The other copies could go too, with a cache preallocated once and written in place as a ring buffer, since attention does not depend on the order of the keys. Not done here.

**Delay is bounded by one processing step.** A capture thread keeps only the newest frame. If frames were queued instead, the backlog after time $t$ would be

$$
q(t) = \left(f_{\text{cam}} - f_{\text{model}}\right) t .
$$

In one 30 s Windows run the camera delivered 985 frames and the model processed 149. A queue would have held 836 frames at the end, about 168 s of delay at the model's rate.

## How it works

```mermaid
flowchart LR
    subgraph T1["Capture thread, about 33 fps"]
        C["Webcam frame"] --> S["Newest-frame slot<br/>(overwritten)"]
    end
    subgraph T2["Main loop, one model step per frame"]
        S --> P["Crop 16:9, resize<br/>518×294, 777 tokens"]
        P --> M["LingBot-Map step<br/>against the KV cache"]
        M --> B["Back-project,<br/>keep confident points"]
        B --> V["Browser viewer"]
    end
```

The first 8 frames are processed together to fix the world frame and scale; every later frame is processed alone against the KV cache. From the predicted depth $D$, intrinsics $K = (f_x, f_y, c_x, c_y)$ and pose $[R \mid \mathbf{t}]$, every second pixel is back-projected:

$$
\mathbf{X}(u,v) = R\left(D(u,v)\begin{pmatrix}(u-c_x)/f_x \\ (v-c_y)/f_y \\ 1\end{pmatrix}\right) + \mathbf{t}
$$

## Changes to LingBot-Map

| File | Change |
|---|---|
| `lingbot_streamer.py` | New. Frame-by-frame wrapper with `reset()` and `step(frame)`; returns each frame's outputs instead of accumulating them on the GPU. |
| `live_lingbot.py` | New. Capture thread, main loop, back-projection, confidence filtering, viewer, and logging of FPS, delay and memory. |
| `stream_test.py` | New. Builds the model with `demo.py`'s settings; single-frame preprocessing. |
| `lingbot_map/layers/attention.py` | Modified. Redundant KV-cache clone removed in the SDPA path. |
| `patch_attn.py` | New. Applies or undoes that change, keeping a backup. |

## Run it

Install LingBot-Map as in [UPSTREAM_README.md](UPSTREAM_README.md), with FlashInfer on Linux, then download the weights:

```bash
hf download robbyant/lingbot-map lingbot-map.pt --local-dir ~/models/lingbot-map
python live_lingbot.py --list_cameras
python live_lingbot.py --model_path ~/models/lingbot-map/lingbot-map.pt --cam 0 \
    --kv_cache_sliding_window 16 --keep_fraction 0.85 --duration 30
```

On Windows add `--use_sdpa`. Open the viewer at `http://localhost:8080`. Keep the camera still for the first 2 s while the scale frames are collected. The run ends with a summary of FPS, delay and memory.

Run plugged in: on battery the laptop GPU is capped at 35 to 60 W. On Ubuntu, enabling `nvidia-powerd` raises the plugged-in limit from 95 W to 145 to 150 W.

## Limits

- Single runs in one room, mostly with a static camera: treat the numbers as indicative.
- Windows with SDPA cannot fit windows of 48 frames or more in 24 GB.
- Allocated memory grows by about 0.2 to 0.3 MB per frame, because a few tokens of every old frame are kept: about 0.05 GB per 30 s.
- Since this work, the LingBot-Map authors have released [Map2SLAM](https://github.com/robbyant-research/Map2SLAM), a real-time SLAM system built on LingBot-Map.

## License and credit

Modified from [Robbyant/lingbot-map](https://github.com/Robbyant/lingbot-map), released under the Apache License 2.0 ([LICENSE.txt](LICENSE.txt)). Modified files carry a notice at the top. If you use the model, cite the authors:

```bibtex
@inproceedings{Chen2026LingBotMap,
  title = {Geometric context transformer for streaming {3D} reconstruction},
  author = {Chen, Lin-Zhuo and Gao, Jian and Zhang, Shangzhan and Chen, Yihang and Xue, Nan and Wang, Jianyuan and Rupprecht, Christian and Cao, Xun and Zhu, Xing and Shen, Yujun and Yao, Yao and Xu, Yinghao},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year = {2026},
  pages = {293--314}
}
```

---

Andrea Emir Sevincel · [andreasevincel.github.io](https://andreasevincel.github.io) · I take fixed-price performance projects on 3D vision models.