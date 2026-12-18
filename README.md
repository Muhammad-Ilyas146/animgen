# animgen

[![tests](https://github.com/Muhammad-Ilyas146/animgen/actions/workflows/tests.yml/badge.svg)](https://github.com/Muhammad-Ilyas146/animgen/actions/workflows/tests.yml)

**From a one-line story idea to a short animation with the same character in every shot.**

Text-to-image models can draw a "small orange fox with a green scarf" beautifully once. Drawing the *same* fox across ten shots is the hard part: the scarf disappears, the color shifts, the body changes shape. animgen is a research pipeline that attacks that problem step by step, and **measures** every step against a fixed test set instead of judging by eye.

> Status: work in progress. Stages 1-3 are built and evaluated; character LoRA and animation are next. See the [experiments log](docs/experiments_log.md) for every run.

## Pipeline

```mermaid
flowchart LR
    A[Story idea<br/>one sentence] --> B[LLM storyboard parser<br/>Gemini + Pydantic]
    B --> C[Shot prompts<br/>CLIP 77-token aware]
    C --> D[Keyframes<br/>SD 1.5 / ControlNet]
    D --> E[Character consistency<br/>LoRA - next]
    E --> F[Animation<br/>planned]
    D --> G[Evaluation<br/>CLIPScore + DINOv2 identity]
```

| Stage | What it does | Status |
|---|---|---|
| Storyboard parser | Turns an idea into validated JSON: characters with fixed appearance, scenes, shots, camera, duration | ✅ Built. 11/11 test ideas parsed on the first attempt |
| Shot prompting | One shared prompt rule for every method; trims to CLIP's 77-token limit (setting, then style, then action) | ✅ Built |
| Plain SD 1.5 baseline | One keyframe per shot, fixed seeds | ✅ Built and measured |
| ControlNet layouts | Depth/canny maps from camera-type templates to control framing | 🧪 Tried, parked (see findings) |
| Character LoRA | Train per-character LoRA from reference images | ⏭️ Next |
| Animation | Keyframes to motion | ⏭️ Planned |

## Results so far

Test set: 10 frozen storyboards in [`eval/test_storyboards/`](eval/test_storyboards), 61 shots, 1-2 characters each.

| Method | CLIPScore (prompt match) | DINOv2 identity (same character across shots) |
|---|---|---|
| Plain SD 1.5, prompt only | 33.83 | **0.527** |
| *Reference: same prompt, 4 different seeds* | | *0.631* |
| *Floor: images from different storyboards* | | *0.112* |

How to read the identity column: 0.112 is what unrelated images score, 0.631 is roughly the best prompt-only generation reaches when nothing but the seed changes. The baseline sits at 0.527. Any character-consistency method has to beat it clearly to count.

Calibration values are in [`eval/baseline_calibration.json`](eval/baseline_calibration.json).

## Findings

- **Prompting alone keeps the style but not the character.** The fox's scarf goes missing, colors change, the body drifts between shots.
- **CLIP silently truncates long prompts.** 2 of 61 shot prompts exceeded 77 tokens; `build_shot_prompt` now trims in a fixed priority order so the character description is never the part that gets cut.
- **Text-only ControlNet layouts don't help identity.** Blob templates per camera type gave weak framing control. Conditioning scale 0.4 was the only usable value on `sb02_fox`, ≥0.5 distorted the character, and close-ups failed at every scale. Parked in favor of LoRA, and to be revisited with depth/lineart taken from real character reference images.
- **Whole-image DINO mixes character and background similarity.** A known limitation; character crops are the planned fix.

## Repository layout

```
src/animgen/
  parser/       schema.py (Pydantic storyboard + validation), prompts.py, llm_client.py (Gemini, validate + retry)
  keyframes/    prompting.py (shared shot prompt, 77-token aware), templates.py (ControlNet layout maps)
  common/       config, paths, seeding
eval/
  test_storyboards/          frozen test set (10 storyboards, 61 shots)
  baselines.py               plain SD 1.5 baseline runner
  metrics.py                 CLIPScore and DINOv2 identity similarity
  run_eval.py                scores a run, writes per-shot and per-character CSVs
  baseline_calibration.json  floor / baseline / reference numbers
configs/base.yaml            seed, resolution, fps, base model
docs/experiments_log.md      every experiment, its config and result
tests/                       offline tests (schema rules, layout templates)
```

## Usage

Generation runs on a GPU (developed on a Colab T4). Run outputs are written to Google Drive (`src/animgen/common/paths.py`).

```bash
pip install -r requirements.txt
```

```python
import os
from animgen.parser.llm_client import parse_storyboard

sb = parse_storyboard(
    "A small fox discovers a frozen pond and learns to slide on the ice.",
    api_key=os.environ["GEMINI_API_KEY"],
)
print(sb.model_dump_json(indent=2))
```

```python
import torch
from diffusers import StableDiffusionPipeline
from eval.baselines import run_plain_sd
from eval.run_eval import evaluate_run

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16
).to("cuda")
run_plain_sd(pipe, "eval/test_storyboards/sb02_fox.json", run_id="my_run")
shots_df, identity_df = evaluate_run("my_run")
```

## Tests

```bash
pip install pyyaml "pydantic>=2" numpy pillow pytest
pytest
```

The tests need no GPU or API key: they check the storyboard validation rules (unknown characters, 5-40 s total length, camera types, id format), that the frozen test set still parses (10 storyboards, 61 shots), and the ControlNet layout maps.

## License

MIT
