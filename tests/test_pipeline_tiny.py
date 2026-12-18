"""Runs every stage on a tiny random Stable Diffusion: references -> LoRA -> keyframes ->
Text2Video-Zero -> film. Needs torch, diffusers, peft and imageio (no GPU, no model download)."""
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("peft")
pytest.importorskip("imageio")

from animgen.parser.schema import Storyboard  # noqa: E402

TEST_SET = Path(__file__).resolve().parents[1] / "eval" / "test_storyboards"


@pytest.fixture(scope="module")
def pipe(tmp_path_factory):
    from tiny_pipe import tiny_pipe
    return tiny_pipe(tmp_path_factory.mktemp("tiny"))


def fake_embed(images):
    """Stand-in for DINOv2: mean colour, normalised (keeps the test offline)."""
    e = torch.tensor(np.stack([np.asarray(im, dtype=np.float32).mean((0, 1)) for im in images]))
    return torch.nn.functional.normalize(e + 1e-3, dim=-1)


def test_lora_trains_saves_and_leaves_unet_clean(pipe, tmp_path):
    from PIL import Image
    from animgen.character.lora import LoraTrainConfig, train_character_lora
    before = {k: v.clone() for k, v in pipe.unet.state_dict().items()}
    imgs = [Image.new("RGB", (64, 64), (200, 120, 40)) for _ in range(2)]
    info = train_character_lora(pipe, imgs, "zqfoxy small orange fox", tmp_path / "lora",
                                LoraTrainConfig(steps=3, resolution=64), adapter_name="foxy",
                                log_every=0)
    assert info["n_images"] == 2
    assert any(p.suffix == ".safetensors" for p in (tmp_path / "lora").iterdir())
    after = pipe.unet.state_dict()
    assert set(after) == set(before)                      # adapter removed again
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_full_pipeline_on_one_storyboard(pipe, tmp_path):
    from animgen.pipeline import run
    sb = Storyboard(**json.loads((TEST_SET / "sb02_fox.json").read_text()))
    m = run(sb, tmp_path, pipe=pipe, size=64, steps=4, n_refs=3, keep=2, lora_steps=2,
            frames=3, anim_shots=["s1_shot1", "s3_shot2"], embed=fake_embed,
            stages=("plain", "lora", "animate"))
    shots = [s.id for sc in sb.scenes for s in sc.shots]
    for method in ("plain", "lora"):
        assert all((tmp_path / method / f"{s}.png").exists() for s in shots)
    cfg = json.loads((tmp_path / "lora" / "config.json").read_text())
    assert all("zqfoxy" in v["prompt"] and "zqfoxy" not in v["eval_prompt"]
               for v in cfg["shots"].values())
    sel = json.loads((tmp_path / "characters" / "foxy" / "selected.json").read_text())
    assert len(sel["selected"]) == 2
    assert len(list((tmp_path / "anim" / "s3_shot2").glob("frame_*.png"))) == 3
    assert (tmp_path / "anim" / "film.mp4").stat().st_size > 0
    assert m["animation"]["film_frames"] > 0
    # attention processors are restored after Text2Video-Zero
    assert not any("CrossFrame" in type(p).__name__ for p in pipe.unet.attn_processors.values())
