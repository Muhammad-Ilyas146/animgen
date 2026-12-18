"""Reference images for a character, made with the base model itself.

DreamBooth needs a few pictures of the subject. A storyboard character has none, so we draw
candidates from a character-sheet prompt and keep the ones that look most like each other:
the medoid (highest mean similarity to the rest) and its nearest neighbours. Similarity is
DINOv2, the same embedding used to score identity.
"""
from __future__ import annotations

import time

import numpy as np


def reference_prompt(sb, char) -> str:
    return (f"{sb.style}, character sheet of {char.appearance}, full body, centered, "
            f"simple plain background")


def generate_candidates(pipe, sb, char, n=8, base_seed=1000, steps=25, cfg=7.5, size=512,
                        negative_prompt=None):
    import torch
    gen_device = "cpu" if pipe.device.type == "mps" else pipe.device.type
    images = []
    for i in range(n):
        t0 = time.time()
        g = torch.Generator(gen_device).manual_seed(base_seed + i)
        images.append(pipe(reference_prompt(sb, char), negative_prompt=negative_prompt,
                           num_inference_steps=steps, guidance_scale=cfg, height=size,
                           width=size, generator=g).images[0])
        print(f"  {char.id} candidate {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
    return images


def select_consistent(emb, k=4) -> tuple[list[int], np.ndarray]:
    """Pick k rows of a normalised embedding matrix that agree most with each other.

    Returns the chosen indices (medoid first) and the full similarity matrix.
    """
    e = np.asarray(emb, dtype=np.float64)
    sim = e @ e.T
    n = len(e)
    k = min(k, n)
    off = (sim.sum(1) - np.diag(sim)) / max(n - 1, 1)
    medoid = int(np.argmax(off))
    order = [i for i in np.argsort(-sim[medoid]) if i != medoid]
    return [medoid] + [int(i) for i in order[:k - 1]], sim
