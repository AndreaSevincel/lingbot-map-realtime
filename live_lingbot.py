"""
Live LingBot-Map: webcam -> frame-by-frame reconstruction -> browser viewer, with timing logs.

Pipeline (one model step per displayed frame):

  capture thread : reads the camera continuously and keeps ONLY the newest frame
                   (older frames are dropped, so a slow model never builds a queue)
  main loop      : newest frame -> preprocess -> LingBotStreamer.step()
                   -> world points + camera pose -> viser (http://localhost:8080)

Logged per frame: capture time, model time, end-to-end delay (capture -> sent to viewer),
GPU memory. Summary at the end: fps, delay (median / p95), memory slope.

Run from the lingbot-map folder (stream_test.py and lingbot_streamer.py next to it):

  python live_lingbot.py --list_cameras
  python live_lingbot.py --model_path %USERPROFILE%\\models\\lingbot-map\\lingbot-map.pt ^
      --cam 0 --use_sdpa --kv_cache_sliding_window 32 --duration 30

Keep the camera still and the scene visible for the first ~2 s: the first 8 frames
fix the world frame and the scale.
"""

import argparse
import csv
import json
import os
import sys
import threading
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import viser
import viser.transforms as vtf

import demo
from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri
from lingbot_streamer import LingBotStreamer
from stream_test import demo_args, preprocess_frame


# --------------------------------------------------------------------------- camera
def open_camera(index, width, height, fps):
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [cv2.CAP_V4L2, cv2.CAP_ANY]
    for be in backends:
        cap = cv2.VideoCapture(index, be)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
    return None


def list_cameras(max_index=5):
    for i in range(max_index):
        cap = open_camera(i, 640, 480, 30)
        if cap is None:
            print(f"camera {i}: not available")
            continue
        ok, f = cap.read()
        print(f"camera {i}: {'OK ' + str(f.shape[1]) + 'x' + str(f.shape[0]) if ok else 'opens but no frame'}")
        cap.release()


class LatestFrame:
    """Background capture keeping only the newest frame."""

    def __init__(self, cap):
        self.cap = cap
        self.lock = threading.Lock()
        self.frame, self.t, self.seq = None, 0.0, 0
        self.captured = 0
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            ok, f = self.cap.read()
            t = time.perf_counter()
            if not ok:
                time.sleep(0.005)
                continue
            with self.lock:
                self.frame, self.t, self.seq = f, t, self.seq + 1
                self.captured += 1

    def get_newer_than(self, seq, timeout=1.0):
        t_end = time.perf_counter() + timeout
        while time.perf_counter() < t_end:
            with self.lock:
                if self.frame is not None and self.seq > seq:
                    return self.frame.copy(), self.t, self.seq
            time.sleep(0.001)
        return None, None, seq

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list_cameras", action="store_true")
    ap.add_argument("--model_path")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--duration", type=float, default=30.0, help="seconds of streaming after warm-up; 0 = until Ctrl+C")
    ap.add_argument("--use_sdpa", action="store_true")
    ap.add_argument("--kv_cache_sliding_window", type=int, default=None)
    ap.add_argument("--camera_num_iterations", type=int, default=None)
    ap.add_argument("--keyframe_interval", type=int, default=1)
    ap.add_argument("--keep_fraction", type=float, default=0.7,
                    help="show the most confident fraction of points in each frame")
    ap.add_argument("--crop", choices=["16:9", "none"], default="16:9",
                    help="centre-crop the camera image before the model (16:9 = same tokens as the test clip)")
    ap.add_argument("--point_stride", type=int, default=2, help="display every n-th pixel in each axis")
    ap.add_argument("--point_size", type=float, default=0.008)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--out", default="live_runs")
    a = ap.parse_args()

    if a.list_cameras:
        list_cameras()
        return
    if not a.model_path:
        sys.exit("--model_path is required")

    run_dir = os.path.join(a.out, time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    device = torch.device("cuda")

    # ---- model (exactly as demo.py builds it)
    extra = ["--model_path", a.model_path, "--video_path", "live"]
    if a.use_sdpa:
        extra.append("--use_sdpa")
    if a.kv_cache_sliding_window is not None:
        extra += ["--kv_cache_sliding_window", str(a.kv_cache_sliding_window)]
    if a.camera_num_iterations is not None:
        extra += ["--camera_num_iterations", str(a.camera_num_iterations)]
    args = demo_args(extra)
    model = demo.load_model(args, device)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    model.aggregator = model.aggregator.to(dtype=dtype)
    streamer = LingBotStreamer(model, scale_frames=args.num_scale_frames,
                               keyframe_interval=a.keyframe_interval)
    config = {
        "device": torch.cuda.get_device_name(0), "platform": sys.platform,
        "attention": "sdpa" if args.use_sdpa else "flashinfer",
        "kv_cache_sliding_window": args.kv_cache_sliding_window,
        "camera_num_iterations": args.camera_num_iterations,
        "num_scale_frames": args.num_scale_frames, "keyframe_interval": a.keyframe_interval,
        "camera_request": f"{a.width}x{a.height}", "crop": a.crop, "keep_fraction": a.keep_fraction,
        "point_stride": a.point_stride,
    }
    print(json.dumps(config, indent=2))

    # ---- viewer
    server = viser.ViserServer(port=a.port)
    server.scene.set_up_direction("-y")                       # OpenCV camera convention
    gui_fps = server.gui.add_text("fps", initial_value="-", disabled=True)
    gui_delay = server.gui.add_text("delay (ms)", initial_value="-", disabled=True)
    gui_state = server.gui.add_text("state", initial_value="warming up", disabled=True)
    print(f"Viewer: http://localhost:{a.port}")

    # ---- camera
    cap = open_camera(a.cam, a.width, a.height, 30)
    if cap is None:
        sys.exit(f"Could not open camera {a.cam}. Try --list_cameras.")
    grabber = LatestFrame(cap)
    time.sleep(0.5)

    log, cam_centres = [], []
    seq, n_shown = 0, 0
    t_stream_start = None
    torch.cuda.reset_peak_memory_stats()

    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
            streamer.reset()
            while True:
                frame, t_cap, seq = grabber.get_newer_than(seq)
                if frame is None:
                    print("no camera frame for 1 s")
                    continue

                t0 = time.perf_counter()
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if a.crop == "16:9":
                    h0, w0 = rgb.shape[:2]
                    target_h = int(round(w0 * 9 / 16))
                    if target_h < h0:
                        top = (h0 - target_h) // 2
                        rgb = rgb[top:top + target_h]
                x = preprocess_frame(rgb, args.image_size, args.patch_size)
                out = streamer.step(x)
                torch.cuda.synchronize()
                t_model = time.perf_counter()

                if out is None:                               # still buffering the scale frames
                    gui_state.value = f"warming up {streamer.num_seen}/{streamer.scale_frames} (keep still)"
                    log.append({"seq": seq, "phase": "buffer", "t_cap": t_cap,
                                "model_ms": (t_model - t0) * 1000})
                    continue

                # last frame of this output (the scale phase returns 8 at once)
                H, W = x.shape[-2:]
                ext, intr = pose_encoding_to_extri_intri(out["pose_enc"][:, -1:].float(), (H, W))
                c2w = ext[0, 0].cpu().numpy()                 # [3,4] camera-to-world
                K = intr[0, 0].cpu().numpy()
                if "world_points" in out:
                    pts = out["world_points"][0, -1].float()  # [H,W,3]
                    conf = out["world_points_conf"][0, -1].float()
                else:
                    # unproject depth with the predicted pose: X = R (D K^-1 [u,v,1]) + t
                    depth = out["depth"][0, -1, ..., 0].float()             # [H,W]
                    conf = out["depth_conf"][0, -1].float()
                    Kt = intr[0, 0].float().to(depth.device)
                    c2w_t = ext[0, 0].float().to(depth.device)
                    v, u = torch.meshgrid(torch.arange(H, device=depth.device, dtype=torch.float32),
                                          torch.arange(W, device=depth.device, dtype=torch.float32),
                                          indexing="ij")
                    x_cam = (u - Kt[0, 2]) / Kt[0, 0] * depth
                    y_cam = (v - Kt[1, 2]) / Kt[1, 1] * depth
                    p_cam = torch.stack([x_cam, y_cam, depth], dim=-1)     # [H,W,3]
                    pts = p_cam @ c2w_t[:, :3].T + c2w_t[:, 3]
                s = a.point_stride
                pts, conf = pts[::s, ::s].reshape(-1, 3), conf[::s, ::s].reshape(-1)
                cols = (x[:, ::s, ::s].permute(1, 2, 0).reshape(-1, 3) * 255).to(torch.uint8)
                if n_shown == 0:
                    q = torch.quantile(conf.float(), torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0], device=conf.device))
                    print(f"confidence quantiles (0,10,50,90,100%): {[round(float(v), 3) for v in q]}  "
                          f"frame {W}x{H}, {(W // args.patch_size) * (H // args.patch_size)} tokens")
                thr = torch.quantile(conf.float(), 1.0 - a.keep_fraction) if a.keep_fraction < 1 else conf.min() - 1
                keep = conf >= thr
                pts_np = pts[keep].cpu().numpy().astype(np.float32)
                cols_np = cols[keep.cpu()].numpy()

                R, t = c2w[:, :3], c2w[:, 3]
                cam_centres.append(t.copy())
                fov_y = 2 * np.arctan(H / (2 * K[1, 1]))
                ctx = server.atomic() if hasattr(server, "atomic") else None
                if ctx is not None:
                    ctx.__enter__()
                server.scene.add_point_cloud("/live/points", pts_np, cols_np,
                                             point_size=a.point_size, point_shape="rounded")
                server.scene.add_camera_frustum("/live/camera", fov=float(fov_y), aspect=W / H, scale=0.08,
                                                wxyz=vtf.SO3.from_matrix(R).wxyz, position=t,
                                                color=(220, 40, 40))
                server.scene.add_point_cloud("/live/trajectory", np.array(cam_centres, dtype=np.float32),
                                             np.tile(np.array([[220, 40, 40]], np.uint8), (len(cam_centres), 1)),
                                             point_size=0.01)
                if ctx is not None:
                    ctx.__exit__(None, None, None)
                if hasattr(server, "flush"):
                    server.flush()
                t_shown = time.perf_counter()

                if t_stream_start is None:
                    t_stream_start = t_shown
                n_shown += 1
                rec = {"seq": seq, "phase": out["phase"], "keyframe": bool(out["is_keyframe"]),
                       "t_cap": t_cap, "model_ms": (t_model - t0) * 1000,
                       "display_ms": (t_shown - t_model) * 1000,
                       "delay_ms": (t_shown - t_cap) * 1000,
                       "points": int(len(pts_np)),
                       "mem_alloc_gb": torch.cuda.memory_allocated() / 1e9,
                       "mem_reserved_gb": torch.cuda.memory_reserved() / 1e9,
                       "cam_x": float(t[0]), "cam_y": float(t[1]), "cam_z": float(t[2])}
                log.append(rec)

                recent = [r for r in log[-20:] if "delay_ms" in r]
                if len(recent) > 1:
                    span = recent[-1]["t_cap"] - recent[0]["t_cap"]
                    if span > 0:
                        gui_fps.value = f"{(len(recent) - 1) / span:.1f}"
                gui_delay.value = f"{rec['delay_ms']:.0f}"
                gui_state.value = "streaming"
                if n_shown % 20 == 0:
                    print(f"[{n_shown:4d}] model {rec['model_ms']:6.1f} ms  delay {rec['delay_ms']:6.1f} ms  "
                          f"mem {rec['mem_alloc_gb']:.2f}/{rec['mem_reserved_gb']:.2f} GB  pts {rec['points']}")

                if a.duration and (t_shown - t_stream_start) >= a.duration:
                    break
    except KeyboardInterrupt:
        print("stopped")
    finally:
        grabber.stop()

    # ---- logs and summary
    with open(os.path.join(run_dir, "frames.csv"), "w", newline="") as f:
        keys = sorted({k for r in log for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(log)

    shown = [r for r in log if "delay_ms" in r and r["phase"] == "stream"]
    summary = dict(config)
    if len(shown) > 10:
        shown = shown[5:]                                    # skip first frames after warm-up
        caps = np.array([r["t_cap"] for r in shown])
        delay = np.array([r["delay_ms"] for r in shown])
        model_ms = np.array([r["model_ms"] for r in shown])
        mem = np.array([r["mem_reserved_gb"] for r in shown])
        summary.update({
            "frames_shown": len(shown),
            "camera_frames_captured": grabber.captured,
            "duration_s": float(caps[-1] - caps[0]),
            "fps_end_to_end": float((len(shown) - 1) / (caps[-1] - caps[0])),
            "model_ms_median": float(np.median(model_ms)),
            "delay_ms_median": float(np.median(delay)), "delay_ms_p95": float(np.percentile(delay, 95)),
            "delay_ms_first10": float(np.median(delay[:10])), "delay_ms_last10": float(np.median(delay[-10:])),
            "mem_reserved_gb_first": float(mem[0]), "mem_reserved_gb_last": float(mem[-1]),
            # slope over the second half only: the first part includes the window filling up
            "mem_reserved_slope_gb_per_min_steady": float(
                np.polyfit(caps[len(caps) // 2:] - caps[0], mem[len(mem) // 2:], 1)[0] * 60),
            "delay_ms_slope_per_min_steady": float(
                np.polyfit(caps[len(caps) // 2:] - caps[0], delay[len(delay) // 2:], 1)[0] * 60),
            "peak_mem_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
            "peak_mem_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
        })
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Logs in {run_dir}. The viewer stays open; press Ctrl+C to exit.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()