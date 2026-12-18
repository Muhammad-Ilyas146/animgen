import json
import pathlib

import pytest
from pydantic import ValidationError

from animgen.parser.schema import Storyboard

TEST_SET = sorted(pathlib.Path("eval/test_storyboards").glob("sb*.json"))


def _minimal(**overrides):
    sb = {
        "title": "t",
        "style": "flat 2D cartoon",
        "characters": [{"id": "mia", "name": "Mia", "appearance": "yellow raincoat"}],
        "scenes": [{"id": "s1", "setting": "street", "shots": [
            {"id": "s1_shot1", "description": "Mia walks", "characters": ["mia"],
             "camera": "wide", "duration_sec": 6}]}],
    }
    sb.update(overrides)
    return sb


def test_frozen_test_set_is_valid():
    assert len(TEST_SET) == 10
    shots = 0
    for path in TEST_SET:
        sb = Storyboard(**json.loads(path.read_text()))
        shots += sum(len(scene.shots) for scene in sb.scenes)
    assert shots == 61


def test_unknown_character_rejected():
    bad = _minimal()
    bad["scenes"][0]["shots"][0]["characters"] = ["ghost"]
    with pytest.raises(ValidationError, match="unknown characters"):
        Storyboard(**bad)


def test_total_duration_must_be_5_to_40_seconds():
    bad = _minimal()
    bad["scenes"][0]["shots"][0]["duration_sec"] = 2
    with pytest.raises(ValidationError, match="outside the 5 to 40"):
        Storyboard(**bad)


def test_camera_must_be_known():
    bad = _minimal()
    bad["scenes"][0]["shots"][0]["camera"] = "drone"
    with pytest.raises(ValidationError):
        Storyboard(**bad)


def test_character_ids_are_lowercase_slugs():
    bad = _minimal(characters=[{"id": "Mia Lee", "name": "Mia", "appearance": "x"}])
    with pytest.raises(ValidationError):
        Storyboard(**bad)
