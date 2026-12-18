"""Animation stage: Text2Video-Zero (Khachatryan et al., 2023).

No video training: Stable Diffusion draws all frames together, with
  * motion dynamics in the latents (a global translation per frame, set by the shot's camera),
  * cross-frame attention, where every frame attends to the first one, so the subject and the
    background keep their look inside the shot.
The character LoRAs stay active, so the same character appears across shots.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from animgen.keyframes.generate import iter_shots
from animgen.keyframes.prompting import NEGATIVE_PROMPT, build_shot_prompt

# camera type -> (motion_field_strength_x, motion_field_strength_y); gentler than the paper's 12
CAMERA_MOTION = {
    "wide": (8.0, 0.0),
    "medium": (5.0, 2.0),
    "close_up": (2.0, 2.0),
    "over_shoulder": (5.0, 0.0),
    "top_down": (0.0, 6.0),
}


def make_video_pipe(pipe):
    """A TextToVideoZeroPipeline sharing the weights (and loaded LoRAs) of an SD pipeline.

    Text2Video-Zero swaps the UNet's attention processors for cross-frame ones; the originals
    are returned so they can be put back with restore_attention().
    """
    from diffusers import TextToVideoZeroPipeline
    saved = dict(pipe.unet.attn_processors)
    c = pipe.components
    vp = TextToVideoZeroPipeline(vae=c["vae"], text_encoder=c["text_encoder"],
                                 tokenizer=c["tokenizer"], unet=c["unet"],
                                 scheduler=c["scheduler"], safety_checker=None,
                                 feature_extractor=c.get("feature_extractor"),
                                 requires_safety_checker=False)
    vp.set_progress_bar_config(disable=True)
    return vp, saved


def restore_attention(pipe, saved) -> None:
    pipe.unet.set_attn_processor(saved)


def t0_t1(steps: int) -> tuple[int, int]:
    """The paper uses t0=44, t1=47 for 50 steps; keep the same fractions for other step counts."""
    t0 = min(steps - 2, max(0, round(44 / 50 * steps)))
    return t0, min(steps - 1, max(t0 + 1, round(47 / 50 * steps)))


def animate_shot(video_pipe, prompt, camera="medium", frames=8, seed=42, steps=25, cfg=7.5,
                 size=512):
    mx, my = CAMERA_MOTION.get(camera, CAMERA_MOTION["medium"])
    t0, t1 = t0_t1(steps)
    gen_device = "cpu" if video_pipe.device.type == "mps" else video_pipe.device.type
    g = torch.Generator(gen_device).manual_seed(seed)
    res = video_pipe(prompt=prompt, negative_prompt=NEGATIVE_PROMPT, video_length=frames,
                     height=size, width=size, num_inference_steps=steps, guidance_scale=cfg,
                     motion_field_strength_x=mx, motion_field_strength_y=my, t0=t0, t1=t1,
                     generator=g, output_type="np").images
    return [Image.fromarray((np.clip(f, 0, 1) * 255).round().astype(np.uint8)) for f in res]


def animate_storyboard(pipe, sb, out_dir, triggers=None, on_shot=None, frames=8, base_seed=42,
                       steps=25, cfg=7.5, size=512, only_shots=None) -> dict:
    """Animate every shot to out_dir/<shot>/frame_XX.png (skips finished shots)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vp, saved = make_video_pipe(pipe)
    log = {"method": "text2video_zero", "frames": frames, "steps": steps, "cfg": cfg,
           "resolution": size, "t0_t1": t0_t1(steps), "shots": {}}
    try:
        for i, (scene, shot) in enumerate(iter_shots(sb)):
            if only_shots and shot.id not in only_shots:
                continue
            prompt = build_shot_prompt(sb, scene, shot, triggers)
            d = out / shot.id
            log["shots"][shot.id] = {"seed": base_seed + i, "prompt": prompt,
                                     "camera": shot.camera,
                                     "motion": CAMERA_MOTION.get(shot.camera)}
            if d.exists() and len(list(d.glob("frame_*.png"))) == frames:
                continue
            if on_shot:
                on_shot(shot)
            t_start = time.time()
            imgs = animate_shot(vp, prompt, shot.camera, frames, base_seed + i, steps, cfg, size)
            print(f"  animated {shot.id}: {frames} frames ({time.time() - t_start:.0f}s)", flush=True)
            d.mkdir(exist_ok=True)
            for k, im in enumerate(imgs):
                im.save(d / f"frame_{k:02d}.png")
    finally:
        restore_attention(pipe, saved)
    (out / "config.json").write_text(json.dumps(log, indent=2))
    return log


def load_frames(shot_dir) -> list:
    return [Image.open(p).convert("RGB") for p in sorted(Path(shot_dir).glob("frame_*.png"))]
