"""One keyframe per shot. The same function renders the baseline (no triggers, no LoRA) and the
LoRA method (triggers + adapters), so the two differ only in what is being tested."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from animgen.keyframes.prompting import NEGATIVE_PROMPT, build_shot_prompt


def iter_shots(sb):
    for scene in sb.scenes:
        for shot in scene.shots:
            yield scene, shot


def render_keyframes(pipe, sb, out_dir, triggers=None, on_shot=None, base_seed=42, steps=25,
                     cfg=7.5, size=512, label="plain") -> dict:
    """Render every shot to out_dir/<shot>.png (skips shots already on disk).

    on_shot(shot) is called before each shot, e.g. to switch the active character LoRAs.
    Seeds are base_seed + shot index for every method, as in the original baseline.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gen_device = "cpu" if pipe.device.type == "mps" else pipe.device.type
    log = {"method": label, "steps": steps, "cfg": cfg, "base_seed": base_seed,
           "resolution": size, "shots": {}}
    for i, (scene, shot) in enumerate(iter_shots(sb)):
        seed = base_seed + i
        prompt = build_shot_prompt(sb, scene, shot, triggers)
        log["shots"][shot.id] = {"seed": seed, "prompt": prompt,
                                 "eval_prompt": build_shot_prompt(sb, scene, shot)}
        path = out / f"{shot.id}.png"
        if path.exists():
            continue
        if on_shot:
            on_shot(shot)
        g = torch.Generator(gen_device).manual_seed(seed)
        t0 = time.time()
        img = pipe(prompt, negative_prompt=NEGATIVE_PROMPT, num_inference_steps=steps,
                   guidance_scale=cfg, height=size, width=size, generator=g).images[0]
        img.save(path)
        print(f"  {label} {shot.id} ({time.time() - t0:.0f}s)", flush=True)
    (out / "config.json").write_text(json.dumps(log, indent=2))
    return log
