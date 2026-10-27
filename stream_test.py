"""
Step 3 of the real-time plan: feed a recorded video to LingBot-Map ONE FRAME AT A TIME
through LingBotStreamer.step(), as if it came from a live camera, and log:

  - per-frame processing time (preprocess + model step, GPU-synchronised)
  - GPU memory (allocated) and KV-cache size over time
  - camera poses (camera-to-world) -> static-camera drift
  - optional: check that the streamed outputs match demo-style batch inference

Run from the lingbot-map repo root, with lingbot_streamer.py next to this file:

  CUDA_VISIBLE_DEVICES=7 python stream_test.py \
      --model_path /data/aemirsevincel/lingbot-map/lingbot-map.pt \
      --video /data/aemirsevincel/cut3r/2026-10-20-213407.mp4 \
      --out /data/aemirsevincel/lingbot-map/stream_test \
      --keyframe_interval 3 --check

  # 30-second memory test (ping-pong the clip up to 900 frames):
  ... --total_frames 900
"""

import argparse
import json
import os
import sys
import tempfile
import time

import cv2
import numpy as np
import torch
from PIL import Image
import torchvision.transforms.functional as TF

sys.path.insert(0, os.getcwd())                     # lingbot-map repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import demo                                         # lingbot-map/demo.py
from lingbot_map.utils.load_fn import load_and_preprocess_images
from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri
from lingbot_streamer import LingBotStreamer


# --------------------------------------------------------------------------- helpers
def demo_args(extra):
    """Build demo.py's argument namespace (exact defaults) without running the demo."""
    captured = {}
    orig = argparse.ArgumentParser.parse_args

    def grab(self, *a, **k):
        captured["parser"] = self
        raise SystemExit
    argparse.ArgumentParser.parse_args = grab
    try:
        demo.main()
    except SystemExit:
        pass
    finally:
        argparse.ArgumentParser.parse_args = orig
    return captured["parser"].parse_args(extra)


def preprocess_frame(rgb: np.ndarray, image_size=518, patch=14) -> torch.Tensor:
    """Single-frame version of load_and_preprocess_images(mode='crop'). rgb: HxWx3 uint8."""
    img = Image.fromarray(rgb)
    w, h = img.size
    new_w = image_size
    new_h = round(h * (new_w / w) / patch) * patch
    img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    t = TF.to_tensor(img)                            # [3, H, W] in [0, 1]
    if new_h > image_size:
        top = (new_h - image_size) // 2
        t = t[:, top:top + image_size, :]
    return t


def read_video(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def pingpong(frames, n):
    if n <= len(frames):
        return frames[:n]
    seq, fwd = list(frames), False
    while len(seq) < n:
        seq += (frames[::1] if fwd else frames[::-1])[1:]
        fwd = not fwd
    return seq[:n]


def rot_angle_deg(R0, R):
    c = (np.trace(R0.T @ R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keyframe_interval", type=int, default=3)
    ap.add_argument("--total_frames", type=int, default=0, help="0 = whole clip; >len = ping-pong")
    ap.add_argument("--skip_stats", type=int, default=20, help="ignore first N streamed frames (JIT warm-up)")
    ap.add_argument("--check", action="store_true", help="compare with batch inference_streaming")
    ap.add_argument("--save_points", action="store_true", help="save per-frame world points (large)")
    ap.add_argument("--use_sdpa", action="store_true",
                    help="PyTorch attention instead of FlashInfer (required on Windows)")
    ap.add_argument("--camera_num_iterations", type=int, default=None,
                    help="camera head refinement steps (demo default 4; 1 is faster)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda")

    # ---- model, exactly as demo.py builds it
    extra = ["--model_path", a.model_path, "--video_path", a.video]
    if a.use_sdpa:
        extra.append("--use_sdpa")
    if a.camera_num_iterations is not None:
        extra += ["--camera_num_iterations", str(a.camera_num_iterations)]
    args = demo_args(extra)
    model = demo.load_model(args, device)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    model.aggregator = model.aggregator.to(dtype=dtype)
    print(f"pred_normalization = {getattr(model, 'pred_normalization', None)} "
          f"(if True, batch output is normalised over the whole sequence; streamed output is raw)")
    print(f"num_scale_frames = {args.num_scale_frames}, kv_cache_sliding_window = {args.kv_cache_sliding_window}, "
          f"camera_num_iterations = {args.camera_num_iterations}, use_sdpa = {args.use_sdpa}")

    # ---- frames
    frames = read_video(a.video)
    if a.total_frames:
        frames = pingpong(frames, a.total_frames)
    print(f"{len(frames)} frames")

    # ---- preprocessing check against the library
    tmp = os.path.join(tempfile.mkdtemp(), "f0.png")
    Image.fromarray(frames[0]).save(tmp)
    ref = load_and_preprocess_images([tmp], mode="crop", image_size=args.image_size, patch_size=args.patch_size)[0]
    mine = preprocess_frame(frames[0], args.image_size, args.patch_size)
    diff = (ref - mine).abs().max().item() if ref.shape == mine.shape else float("inf")
    print(f"preprocess check: library {tuple(ref.shape)} vs mine {tuple(mine.shape)}, max |diff| = {diff:.2e}")

    # ---- streaming loop
    streamer = LingBotStreamer(model, scale_frames=args.num_scale_frames,
                               keyframe_interval=a.keyframe_interval)
    log, c2w_all, depth_med, raw_pose, raw_depth = [], [], [], [], []
    H = W = None
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
        streamer.reset()
        for i, rgb in enumerate(frames):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            x = preprocess_frame(rgb, args.image_size, args.patch_size)
            out = streamer.step(x)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if out is None:
                log.append({"i": i, "phase": "buffer", "dt": dt})
                continue

            H, W = x.shape[-2:]
            ext, _ = pose_encoding_to_extri_intri(out["pose_enc"].float(), (H, W))   # C2W [1,S,3,4]
            ext = ext[0].cpu().numpy()
            d = out["depth"][0, ..., 0].float()                                      # [S,H,W]
            for s in range(ext.shape[0]):
                c2w_all.append(ext[s])
                depth_med.append(float(d[s].median()))
            if a.check:
                raw_pose.append(out["pose_enc"].float().cpu())
                raw_depth.append(out["depth"].float().cpu())
            if a.save_points:
                np.save(os.path.join(a.out, f"points_{i:05d}.npy"),
                        out["world_points"][0].float().cpu().numpy().astype(np.float16))

            rec = {"i": i, "phase": out["phase"], "keyframe": bool(out["is_keyframe"]), "dt": dt,
                   "mem_alloc_gb": torch.cuda.memory_allocated() / 1e9}
            if i % 50 == 0:
                rec["kv"] = streamer.cache_info()
                print(f"[{i:4d}] {dt*1000:6.1f} ms  mem {rec['mem_alloc_gb']:.2f} GB  kv {rec['kv']}")
            log.append(rec)

    # ---- timing / memory summary
    stream = [r for r in log if r["phase"] == "stream"][a.skip_stats:]
    dts = np.array([r["dt"] for r in stream])
    mems = np.array([r["mem_alloc_gb"] for r in stream])
    warm = sum(r["dt"] for r in log if r["phase"] in ("buffer", "scale"))
    summary = {
        "device": torch.cuda.get_device_name(0),
        "platform": sys.platform,
        "attention": "sdpa" if args.use_sdpa else "flashinfer",
        "camera_num_iterations": args.camera_num_iterations,
        "frames": len(frames),
        "keyframe_interval": a.keyframe_interval,
        "warmup_s(first_scale_frames)": warm,
        "stream_ms_median": float(np.median(dts) * 1000),
        "stream_ms_p95": float(np.percentile(dts, 95) * 1000),
        "fps_from_median": float(1.0 / np.median(dts)),
        "mem_gb_first": float(mems[0]), "mem_gb_last": float(mems[-1]),
        "mem_gb_slope_per_100_frames": float(np.polyfit(np.arange(len(mems)), mems, 1)[0] * 100),
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
    }

    # ---- static-camera drift (true pose is constant)
    c2w = np.stack(c2w_all)                                  # [N,3,4]
    R0, t0_ = c2w[0, :, :3], c2w[0, :, 3]
    scale = depth_med[0]
    e_rot = np.array([rot_angle_deg(R0, c[:, :3]) for c in c2w])
    e_tr = np.linalg.norm(c2w[:, :, 3] - t0_, axis=1) / scale
    summary.update({
        "drift_rot_deg_final": float(e_rot[-1]), "drift_rot_deg_max": float(e_rot.max()),
        "drift_trans_rel_final": float(e_tr[-1]), "drift_trans_rel_max": float(e_tr.max()),
    })
    np.save(os.path.join(a.out, "c2w.npy"), c2w)
    np.save(os.path.join(a.out, "drift.npy"), np.stack([e_rot, e_tr], 1))

    # ---- equivalence check with batch inference_streaming
    if a.check:
        imgs = torch.stack([preprocess_frame(f, args.image_size, args.patch_size) for f in frames])
        norm_flag = getattr(model, "pred_normalization", False)
        model.pred_normalization = False                      # compare raw outputs
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
            pred = model.inference_streaming(imgs, num_scale_frames=args.num_scale_frames,
                                             keyframe_interval=a.keyframe_interval,
                                             output_device=torch.device("cpu"))
        model.pred_normalization = norm_flag
        sp, sd = torch.cat(raw_pose, 1), torch.cat(raw_depth, 1)
        summary["check_pose_enc_max_abs_diff"] = float((pred["pose_enc"].float() - sp).abs().max())
        summary["check_depth_rel_diff_median"] = float(
            ((pred["depth"].float() - sd).abs() / pred["depth"].float().abs().clamp_min(1e-6)).median())

    with open(os.path.join(a.out, "log.json"), "w") as f:
        json.dump(log, f)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
