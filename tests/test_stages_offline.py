"""Pure-Python checks for the new stages (no torch needed)."""
import json
from pathlib import Path

import numpy as np

from animgen.animate.assemble import assemble, pingpong
from animgen.character.references import select_consistent
from animgen.keyframes import prompting
from animgen.parser.schema import Storyboard

TEST_SET = Path(__file__).resolve().parents[1] / "eval" / "test_storyboards"


class WordTokenizer:
    """Counts words, so prompt tests need no CLIP download."""
    def __call__(self, text, add_special_tokens=False):
        class R: pass
        r = R()
        r.input_ids = text.replace(",", " ,").split()
        return r


def test_select_consistent_picks_the_tight_cluster():
    rng = np.random.default_rng(0)
    centre = rng.normal(size=16)
    cluster = [centre + 0.05 * rng.normal(size=16) for _ in range(4)]
    outliers = [rng.normal(size=16) for _ in range(4)]
    e = np.array(outliers[:2] + cluster + outliers[2:])
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    idx, sim = select_consistent(e, k=4)
    assert sorted(idx) == [2, 3, 4, 5]
    assert sim.shape == (8, 8)


def test_triggers_only_add_words_and_never_get_trimmed():
    prompting.set_tokenizer(WordTokenizer())
    sb = Storyboard(**json.loads((TEST_SET / "sb02_fox.json").read_text()))
    scene, shot = sb.scenes[0], sb.scenes[0].shots[0]
    plain = prompting.build_shot_prompt(sb, scene, shot)
    trig = prompting.build_shot_prompt(sb, scene, shot, {"foxy": "zqfoxy"})
    assert "zqfoxy small orange fox" in trig
    assert trig.replace("zqfoxy ", "") == plain


def test_every_test_prompt_with_triggers_fits_and_keeps_the_character():
    prompting.set_tokenizer(WordTokenizer())
    for p in sorted(TEST_SET.glob("sb*.json")):
        sb = Storyboard(**json.loads(p.read_text()))
        trig = {c.id: f"zq{c.id}" for c in sb.characters}
        for scene in sb.scenes:
            for shot in scene.shots:
                text = prompting.build_shot_prompt(sb, scene, shot, trig)
                for cid in shot.characters:
                    assert f"zq{cid}" in text


def test_pingpong_and_assemble_lengths():
    from PIL import Image
    frames = [Image.new("RGB", (8, 8), (i * 30, 0, 0)) for i in range(8)]
    assert len(pingpong(frames)) == 8 + 6 + 7
    film = assemble([frames, frames], cross=4)
    assert len(film) == 2 * 21 + 4
