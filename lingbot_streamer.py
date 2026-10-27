"""
Frame-by-frame wrapper around LingBot-Map's GCTStream.inference_streaming.

It reproduces exactly the two phases of inference_streaming, but lets frames
arrive one at a time (live camera) instead of as a full video tensor:

  Phase 1 (warm-up): the first `scale_frames` frames are buffered and processed
           together. They fix the world frame and the scale. No output until then.
  Phase 2 (stream):  every later frame is processed alone against the KV cache.
           Non-keyframes attend to the cache but are not stored in it.

Usage:
    streamer = LingBotStreamer(model, scale_frames=8, keyframe_interval=2)
    streamer.reset()
    for frame in frames:                  # frame: [3, H, W] float in [0, 1], preprocessed like demo.py
        out = streamer.step(frame)        # None during warm-up, else dict of per-frame tensors
"""

from typing import Dict, List, Optional

import torch


class LingBotStreamer:
    def __init__(
        self,
        model,
        scale_frames: Optional[int] = None,
        keyframe_interval: int = 1,
        dtype: Optional[torch.dtype] = None,
        output_device: Optional[torch.device] = None,
    ):
        self.model = model
        self.scale_frames = scale_frames if scale_frames is not None else model.num_frame_for_scale
        self.keyframe_interval = max(int(keyframe_interval), 1)
        self.dtype = dtype
        self.output_device = output_device
        self.device = next(model.parameters()).device
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Start a new sequence: empty KV cache, empty warm-up buffer."""
        self.model.clean_kv_cache()
        self._buffer: List[torch.Tensor] = []
        self.num_seen = 0          # frames received
        self.num_streamed = 0      # frames processed in phase 2
        self.warmed_up = False

    def _prep(self, frame: torch.Tensor) -> torch.Tensor:
        """[3,H,W] or [1,3,H,W] -> [1,1,3,H,W] on the model device."""
        if frame.dim() == 3:
            frame = frame.unsqueeze(0)
        frame = frame.unsqueeze(0).to(self.device, non_blocking=True)
        if self.dtype is not None:
            frame = frame.to(self.dtype)
        return frame

    def _out(self, output: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        keys = ("pose_enc", "depth", "depth_conf", "world_points", "world_points_conf")
        res = {k: output[k] for k in keys if k in output}
        if self.output_device is not None:
            res = {k: v.to(self.output_device) for k, v in res.items()}
        return res

    # ------------------------------------------------------------------- step
    @torch.no_grad()
    def step(self, frame: torch.Tensor) -> Optional[Dict[str, torch.Tensor]]:
        """
        Feed one frame.
        Returns None while warming up; on the frame that completes warm-up,
        returns predictions for all scale frames (sequence dim = scale_frames);
        afterwards returns predictions for this single frame (sequence dim = 1),
        plus 'is_keyframe'.
        """
        x = self._prep(frame)
        self.num_seen += 1

        # Phase 1: collect the scale frames, then process them together.
        if not self.warmed_up:
            self._buffer.append(x)
            if len(self._buffer) < self.scale_frames:
                return None
            scale_images = torch.cat(self._buffer, dim=1)        # [1, S0, 3, H, W]
            self._buffer = []
            torch.compiler.cudagraph_mark_step_begin()
            output = self.model.forward(
                scale_images,
                num_frame_for_scale=self.scale_frames,
                num_frame_per_block=self.scale_frames,
                causal_inference=True,
            )
            self.warmed_up = True
            res = self._out(output)
            res["is_keyframe"] = True
            res["phase"] = "scale"
            return res

        # Phase 2: one frame against the KV cache.
        is_keyframe = (self.keyframe_interval <= 1) or (self.num_streamed % self.keyframe_interval == 0)
        if not is_keyframe:
            self.model._set_skip_append(True)
        try:
            torch.compiler.cudagraph_mark_step_begin()
            output = self.model.forward(
                x,
                num_frame_for_scale=self.scale_frames,
                num_frame_per_block=1,
                causal_inference=True,
            )
        finally:
            if not is_keyframe:
                self.model._set_skip_append(False)
        self.num_streamed += 1

        res = self._out(output)
        res["is_keyframe"] = is_keyframe
        res["phase"] = "stream"
        return res

    def cache_info(self) -> Dict:
        return self.model.get_kv_cache_info()
