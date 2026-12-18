"""End to end for one storyboard:

  plain keyframes (baseline) -> reference images per character -> character LoRA
  -> LoRA keyframes -> scores (CLIPScore, DINOv2 identity) -> Text2Video-Zero animation -> film

    python -m animgen.pipeline --storyboard eval/test_storyboards/sb02_fox.json --out runs/demo
    python -m animgen.pipeline --idea "A small fox learns to slide on a frozen pond" --out runs/demo

Every stage writes to disk and is skipped when its output exists, so an interrupted run resumes.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from PIL import Image

from animgen.animate.assemble import assemble, write_gif, write_mp4
from animgen.animate.t2vzero import animate_storyboard, load_frames
from animgen.character.lora import (LoraTrainConfig, instance_prompt, load_character_loras,
                                    train_character_lora, trigger_word, use_characters)
from animgen.character.references import generate_candidates, select_consistent
from animgen.keyframes.generate import iter_shots, render_keyframes
from animgen.keyframes.prompting import NEGATIVE_PROMPT, set_tokenizer
from animgen.parser.schema import Storyboard

ALL_STAGES = ("plain", "lora", "eval", "animate")


def load_pipe(model="stable-diffusion-v1-5/stable-diffusion-v1-5", device="auto",
              scheduler="dpm"):
    """scheduler: "dpm" (DPM-Solver++, good images in ~20 steps) or "default" (model's own)."""
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(model, torch_dtype=dtype, safety_checker=None,
                                                   requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    if scheduler == "dpm":
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True)
    return pipe.to(device)


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def characters_in_shots(sb):
    """Characters that appear in at least one shot, with how many shots each."""
    counts = {c.id: 0 for c in sb.characters}
    for _, shot in iter_shots(sb):
        for c in shot.characters:
            counts[c] += 1
    return counts


def build_characters(pipe, sb, root, n_refs=8, keep=4, steps=25, size=512,
                     lora_cfg: LoraTrainConfig | None = None, embed=None) -> dict:
    """References + LoRA for every character that appears in a shot. Returns {cid: lora_dir}."""
    from animgen.metrics import dino_embed
    embed = embed or dino_embed
    lora_cfg = lora_cfg or LoraTrainConfig(resolution=size)
    out = {}
    for ch in sb.characters:
        if characters_in_shots(sb)[ch.id] == 0:
            continue
        d = Path(root) / "characters" / ch.id
        lora_dir = d / "lora"
        out[ch.id] = lora_dir
        if (lora_dir / "train_info.json").exists():
            continue
        cand_dir = d / "candidates"
        cand_dir.mkdir(parents=True, exist_ok=True)
        cands = sorted(cand_dir.glob("cand_*.png"))
        if len(cands) < n_refs:
            _log(f"{ch.id}: drawing {n_refs} reference candidates")
            imgs = generate_candidates(pipe, sb, ch, n=n_refs, steps=steps, size=size,
                                       negative_prompt=NEGATIVE_PROMPT)
            for i, im in enumerate(imgs):
                im.save(cand_dir / f"cand_{i:02d}.png")
            cands = sorted(cand_dir.glob("cand_*.png"))
        images = [Image.open(p).convert("RGB") for p in cands]
        idx, sim = select_consistent(embed(images), k=keep)
        n = len(images)
        all_mean = float((sim.sum() - sim.trace()) / (n * (n - 1)))
        sel = sim[[[i] for i in idx], idx]
        sel_mean = float((sel.sum() - sel.trace()) / (len(idx) * (len(idx) - 1))) if len(idx) > 1 else None
        (d / "selected.json").write_text(json.dumps(
            {"selected": [cands[i].name for i in idx], "dino_mean_all_candidates": all_mean,
             "dino_mean_selected": sel_mean}, indent=2))
        _log(f"{ch.id}: kept {len(idx)}/{n} refs (DINO {all_mean:.3f} -> {sel_mean:.3f}); "
             f"training LoRA, {lora_cfg.steps} steps")
        train_character_lora(pipe, [images[i] for i in idx], instance_prompt(sb, ch), lora_dir,
                             lora_cfg, adapter_name=ch.id)
    return out


def score(sb, img_dir) -> dict:
    """CLIPScore against the plain (trigger-free) prompt and DINOv2 identity per character."""
    from animgen.metrics import clip_scores, identity_sim
    cfg = json.loads((Path(img_dir) / "config.json").read_text())
    shots = [s for _, s in iter_shots(sb)]
    imgs = {s.id: Image.open(Path(img_dir) / f"{s.id}.png").convert("RGB") for s in shots}
    cs = clip_scores([imgs[s.id] for s in shots], [cfg["shots"][s.id]["eval_prompt"] for s in shots])
    ident = {}
    for ch in sb.characters:
        ims = [imgs[s.id] for s in shots if ch.id in s.characters]
        if len(ims) >= 2:
            ident[ch.id] = identity_sim(ims)
    return {"clip_per_shot": dict(zip([s.id for s in shots], cs)),
            "clip_mean": sum(cs) / len(cs), "identity": ident,
            "identity_mean": (sum(ident.values()) / len(ident)) if ident else None}


def run(storyboard, out, pipe=None, model="stable-diffusion-v1-5/stable-diffusion-v1-5",
        device="auto", scheduler="dpm", stages=ALL_STAGES, size=512, steps=25, n_refs=8, keep=4, lora_steps=400,
        lora_rank=8, frames=8, anim_steps=None, anim_shots=None, fps=8, embed=None):
    sb = storyboard if isinstance(storyboard, Storyboard) else \
        Storyboard(**json.loads(Path(storyboard).read_text()))
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    (root / "storyboard.json").write_text(sb.model_dump_json(indent=2))
    pipe = pipe or load_pipe(model, device, scheduler)
    set_tokenizer(pipe.tokenizer)
    metrics_path = root / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics["settings"] = {"model": model, "scheduler": type(pipe.scheduler).__name__,
                           "size": size, "steps": steps, "refs": n_refs,
                           "keep": keep, "lora_steps": lora_steps, "lora_rank": lora_rank,
                           "frames": frames, "device": str(pipe.device)}
    timings = metrics.setdefault("seconds", {})

    def timed(name, fn):
        t = time.time()
        r = fn()
        timings[name] = round(time.time() - t + timings.get(name, 0), 1)
        return r

    if "plain" in stages:
        _log("baseline keyframes (prompt only)")
        timed("plain", lambda: render_keyframes(pipe, sb, root / "plain", steps=steps, size=size,
                                                label="plain_sd"))

    lora_dirs, triggers = {}, {}
    if any(s in stages for s in ("lora", "animate")):
        lora_dirs = timed("characters", lambda: build_characters(
            pipe, sb, root, n_refs=n_refs, keep=keep, steps=steps, size=size,
            lora_cfg=LoraTrainConfig(steps=lora_steps, rank=lora_rank, resolution=size),
            embed=embed))
        load_character_loras(pipe, lora_dirs)
        triggers = {cid: trigger_word(cid) for cid in lora_dirs}

    def on_shot(shot):
        use_characters(pipe, shot.characters)

    if "lora" in stages:
        _log("LoRA keyframes")
        timed("lora", lambda: render_keyframes(pipe, sb, root / "lora", triggers=triggers,
                                               on_shot=on_shot, steps=steps, size=size,
                                               label="lora_sd"))

    if "eval" in stages:
        _log("scoring")
        for m in ("plain", "lora"):
            if (root / m / "config.json").exists():
                metrics[m] = score(sb, root / m)
        refs = {}
        for cid in lora_dirs:
            p = root / "characters" / cid / "selected.json"
            if p.exists():
                refs[cid] = json.loads(p.read_text())
        metrics["references"] = refs

    if "animate" in stages:
        _log("animating with Text2Video-Zero")
        from diffusers import DDIMScheduler
        keyframe_sched = pipe.scheduler
        pipe.scheduler = DDIMScheduler.from_config(keyframe_sched.config)
        try:
            timed("animate", lambda: animate_storyboard(
                pipe, sb, root / "anim", triggers=triggers, on_shot=on_shot, frames=frames,
                steps=anim_steps or steps, size=size, only_shots=anim_shots))
        finally:
            pipe.scheduler = keyframe_sched
        shot_ids = [s.id for _, s in iter_shots(sb) if not anim_shots or s.id in anim_shots]
        clips = [load_frames(root / "anim" / sid) for sid in shot_ids]
        film = assemble(clips, fps=fps)
        write_mp4(film, root / "anim" / "film.mp4", fps=fps)
        write_gif(film, root / "anim" / "film.gif", fps=fps)
        from animgen.metrics import temporal_consistency
        temporal = {sid: temporal_consistency(c, embed) for sid, c in zip(shot_ids, clips)}
        consec = [t["consecutive"] for t in temporal.values() if t["consecutive"] is not None]
        drift = [t["to_first"] for t in temporal.values() if t["to_first"] is not None]
        metrics["animation"] = {"temporal": temporal,
                                "consecutive_mean": sum(consec) / len(consec) if consec else None,
                                "to_first_mean": sum(drift) / len(drift) if drift else None,
                                "film_frames": len(film), "fps": fps}

    metrics_path.write_text(json.dumps(metrics, indent=2))
    _log(f"done -> {root}")
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--storyboard", help="storyboard JSON")
    src.add_argument("--idea", help="one-sentence story idea (needs GEMINI_API_KEY)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--scheduler", default="dpm", choices=["dpm", "default"])
    ap.add_argument("--stages", default=",".join(ALL_STAGES))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--refs", type=int, default=8)
    ap.add_argument("--keep", type=int, default=4)
    ap.add_argument("--lora-steps", type=int, default=400)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--anim-steps", type=int, default=None)
    ap.add_argument("--anim-shots", default=None, help="comma-separated shot ids to animate")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    sb = a.storyboard
    if a.idea:
        from animgen.parser.llm_client import parse_storyboard
        sb = parse_storyboard(a.idea, api_key=os.environ["GEMINI_API_KEY"])
    run(sb, a.out, model=a.model, device=a.device, scheduler=a.scheduler, stages=tuple(a.stages.split(",")),
        size=a.size, steps=a.steps, n_refs=a.refs, keep=a.keep, lora_steps=a.lora_steps,
        lora_rank=a.lora_rank, frames=a.frames, anim_steps=a.anim_steps,
        anim_shots=a.anim_shots.split(",") if a.anim_shots else None)


if __name__ == "__main__":
    main()
