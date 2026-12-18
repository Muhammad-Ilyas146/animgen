"""Turn animated shots into one film: ping-pong each short clip so motion reads, dissolve
between shots, write MP4 (and a small GIF for previews)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def pingpong(frames, loops=1):
    """0..n-1..1 so an 8-frame clip lasts longer without a jump back to the start."""
    seq = list(frames)
    for _ in range(loops):
        seq += list(frames)[-2:0:-1] + list(frames)[1:]
    return seq


def dissolve(a: Image.Image, b: Image.Image, n: int):
    return [Image.blend(a, b, (i + 1) / (n + 1)) for i in range(n)]


def assemble(shots, fps=8, cross=4, loops=1, size=None):
    """shots: list of frame lists, in story order. Returns the film's frames."""
    film = []
    for k, frames in enumerate(shots):
        if size:
            frames = [f.resize((size, size), Image.LANCZOS) for f in frames]
        clip = pingpong(frames, loops)
        if film and cross:
            film += dissolve(film[-1], clip[0], cross)
        film += clip
    return film


def write_mp4(frames, path, fps=8):
    import imageio.v2 as imageio
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8,
                            pixelformat="yuv420p", macro_block_size=8) as w:
        for f in frames:
            w.append_data(np.asarray(f.convert("RGB")))


def write_gif(frames, path, fps=8, size=256):
    small = [f.convert("RGB").resize((size, size), Image.LANCZOS) for f in frames]
    small[0].save(path, save_all=True, append_images=small[1:], duration=int(1000 / fps), loop=0)


def contact_sheet(rows, cell=256, gap=6, bg=(16, 14, 24)):
    """rows: list of image lists -> one grid image (used for README figures)."""
    ncol = max(len(r) for r in rows)
    sheet = Image.new("RGB", (ncol * cell + (ncol - 1) * gap, len(rows) * cell + (len(rows) - 1) * gap), bg)
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            sheet.paste(im.convert("RGB").resize((cell, cell), Image.LANCZOS), (c * (cell + gap), r * (cell + gap)))
    return sheet
