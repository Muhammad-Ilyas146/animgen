# animgen

[![tests](https://github.com/Muhammad-Ilyas146/animgen/actions/workflows/tests.yml/badge.svg)](https://github.com/Muhammad-Ilyas146/animgen/actions/workflows/tests.yml)

**From a one-line story idea to a short animation with the same character in every shot.**

Text-to-image models can draw a "small orange fox with a green scarf" beautifully once. Drawing the *same* fox across ten shots is the hard part: the scarf disappears, the color shifts, the body changes shape. animgen is a research pipeline that attacks that problem step by step, and **measures** every step against a fixed test set instead of judging by eye.

> Status: every stage is built and tested end to end, from one sentence to an MP4. Stages 1-3 are evaluated on the full test set; the LoRA-vs-baseline evaluation of stage 6 is the next run (it needs a GPU, see [Run it](#run-it)). Every experiment is in the [experiments log](docs/experiments_log.md).

This started as my final-year project at Namal University (industrial partner: Sybrid), which combined Stable Diffusion, DreamBooth, ControlNet and Text2Video-Zero. This repository rebuilds it as a measured pipeline: each stage is compared against a simpler baseline on a frozen test set.

## Pipeline

```mermaid
flowchart LR
    A[Story idea<br/>one sentence] --> B[LLM storyboard parser<br/>Gemini + Pydantic]
    B --> C[Shot prompts<br/>CLIP 77-token aware]
    C --> D[Keyframes<br/>SD 1.5 / ControlNet]
    C --> E[Character LoRA<br/>DreamBooth-style]
    E --> D
    D --> F[Animation<br/>Text2Video-Zero]
    F --> H[Film<br/>MP4 + GIF]
    D --> G[Evaluation<br/>CLIPScore + DINOv2 identity]
    F --> G
```

| Stage | What it does | Status |
|---|---|---|
| Storyboard parser | Turns an idea into validated JSON: characters with fixed appearance, scenes, shots, camera, duration | ✅ Built. 11/11 test ideas parsed on the first attempt |
| Shot prompting | One shared prompt rule for every method; trims to CLIP's 77-token limit (setting, then style, then action) | ✅ Built |
| Plain SD 1.5 baseline | One keyframe per shot, fixed seeds | ✅ Built and measured |
| ControlNet layouts | Depth/canny maps from camera-type templates to control framing | 🧪 Tried, parked (see findings) |
| Character LoRA (DreamBooth) | Draws 8 reference candidates per character, keeps the 4 most alike (DINOv2 medoid), trains a rank-8 LoRA on the UNet attention with a rare trigger word | ✅ Built and tested. Evaluation run next |
| Animation (Text2Video-Zero) | Animates each shot with motion dynamics + cross-frame attention, camera type sets the motion; LoRAs stay active so the character carries across shots | ✅ Built and tested |
| Film | Ping-pong clips, dissolves between shots, MP4 + GIF | ✅ Built |
| End-to-end CLI | `python -m animgen.pipeline --idea "..."` runs every stage, resumable | ✅ Built |

## Results so far

Test set: 10 frozen storyboards in [`eval/test_storyboards/`](eval/test_storyboards), 61 shots, 1-2 characters each.

| Method | CLIPScore (prompt match) | DINOv2 identity (same character across shots) |
|---|---|---|
| Plain SD 1.5, prompt only | 33.83 | **0.527** |
| *Reference: same prompt, 4 different seeds* | | *0.631* |
| *Floor: images from different storyboards* | | *0.112* |

How to read the identity column: 0.112 is what unrelated images score, 0.631 is roughly the best prompt-only generation reaches when nothing but the seed changes. The baseline sits at 0.527. Any character-consistency method has to beat it clearly to count.

Calibration values are in [`eval/baseline_calibration.json`](eval/baseline_calibration.json).

### How consistency is attacked

Two different problems, two tools:

- **Across shots** (same fox in shot 1 and shot 6): a DreamBooth-style LoRA. A storyboard character has no photos, so the pipeline makes its own: it draws 8 candidates from a character-sheet prompt and keeps the 4 that DINOv2 rates most alike. On `sb02_fox` (real run, CPU) this raised the mean similarity of the training set from **0.497 to 0.631**. The LoRA learns the trigger word `zqfoxy` for those images, and the trigger is added to every shot prompt with that character. The trigger is the only difference from the baseline prompt, so any change in the scores comes from the LoRA.
- **Within a shot** (same fox in frame 1 and frame 8): Text2Video-Zero. All frames are denoised together, every frame attends to the first one (cross-frame attention), and a global motion field per camera type moves the scene. No video training needed.

What is measured, per method and on the same 61 shots: CLIPScore against the *plain* prompt (trigger removed, so the LoRA gets no free points), DINOv2 identity per character, and for clips the DINOv2 similarity of consecutive frames.

## Findings

- **Prompting alone keeps the style but not the character.** The fox's scarf goes missing, colors change, the body drifts between shots.
- **CLIP silently truncates long prompts.** 2 of 61 shot prompts exceeded 77 tokens; `build_shot_prompt` now trims in a fixed priority order so the character description is never the part that gets cut.
- **Text-only ControlNet layouts don't help identity.** Blob templates per camera type gave weak framing control. Conditioning scale 0.4 was the only usable value on `sb02_fox`, ≥0.5 distorted the character, and close-ups failed at every scale. Parked in favor of LoRA, and to be revisited with depth/lineart taken from real character reference images.
- **Whole-image DINO mixes character and background similarity.** A known limitation; character crops are the planned fix.
- **Reference selection matters before training.** Even with one fixed prompt, SD 1.5 drew the fox differently each time (DINOv2 0.497 across 8 candidates). Training on all 8 would teach the LoRA an average fox; keeping the 4 most alike (0.631) gives it one fox to learn.
- **CPU is enough to prove it runs, not to iterate.** On a 4-core GitHub runner a 384 px image takes 75 s and a LoRA step 4.4 s, so one storyboard is about an hour. Full evaluation belongs on a GPU (a T4 does a storyboard in a few minutes).

## Repository layout

```
src/animgen/
  pipeline.py   end to end: baseline -> references -> LoRA -> keyframes -> scores -> animation -> film
  parser/       schema.py (Pydantic storyboard + validation), prompts.py, llm_client.py (Gemini, validate + retry)
  keyframes/    prompting.py (shared shot prompt, 77-token aware, trigger words), generate.py, templates.py (ControlNet layouts)
  character/    references.py (candidates + DINOv2 medoid selection), lora.py (DreamBooth-style LoRA training/loading)
  animate/      t2vzero.py (Text2Video-Zero, camera -> motion), assemble.py (ping-pong, dissolves, MP4/GIF)
  metrics.py    CLIPScore, DINOv2 identity, clip temporal consistency
  common/       config, paths, seeding
eval/
  test_storyboards/          frozen test set (10 storyboards, 61 shots)
  baselines.py               plain SD 1.5 baseline runner
  metrics.py                 CLIPScore and DINOv2 identity similarity
  run_eval.py                scores a run, writes per-shot and per-character CSVs
  summarize_runs.py          gathers a generate run into one results file + README figures
  baseline_calibration.json  floor / baseline / reference numbers
configs/base.yaml            seed, resolution, fps, base model
docs/experiments_log.md      every experiment, its config and result
tests/                       offline tests, incl. the whole pipeline on a tiny random SD model
.github/workflows/           tests on every push; `generate` runs the real models on CPU runners
```

## Run it

On a GPU (Colab T4 is enough), one storyboard, every stage:

```bash
pip install -e . torch diffusers transformers peft accelerate imageio imageio-ffmpeg
python -m animgen.pipeline --storyboard eval/test_storyboards/sb02_fox.json --out runs/fox
```

From a one-sentence idea (the storyboard is written by Gemini and validated first):

```bash
export GEMINI_API_KEY=...
python -m animgen.pipeline --idea "A small fox discovers a frozen pond and learns to slide on the ice." --out runs/idea
```

Output: `plain/` and `lora/` keyframes, `characters/<id>/` (candidates, selection, LoRA weights), `anim/<shot>/` frames, `anim/film.mp4`, and `metrics.json`. Every stage is skipped when its output exists, so an interrupted run resumes. Useful flags: `--stages plain,lora,eval,animate`, `--size`, `--steps`, `--lora-steps`, `--frames`, `--anim-shots`.

Without a GPU, the `generate` workflow (Actions tab, *Run workflow*) runs the same thing on GitHub's CPU runners, one job per storyboard and one per animated shot. Expect about an hour per storyboard at 384 px.

Scoring the full test set and building the README figures:

```bash
python eval/summarize_runs.py --runs runs --demo sb02_fox
```

## Tests

```bash
pip install pyyaml "pydantic>=2" numpy pillow pytest
pytest                                   # 13 tests, no torch needed

pip install torch diffusers transformers peft accelerate imageio imageio-ffmpeg
pytest tests/test_pipeline_tiny.py       # the whole pipeline on a tiny random SD model, ~15 s on CPU
```

No GPU, API key or model download is needed. The light tests check the storyboard rules (unknown characters, 5-40 s total length, camera types, id format), that the frozen test set still parses (10 storyboards, 61 shots), the ControlNet layout maps, reference selection, trigger words (added, never trimmed) and film assembly. The tiny-model test runs every stage for real: reference candidates, LoRA training (and that the UNet is left exactly as it was), LoRA keyframes, Text2Video-Zero frames, and the MP4. Both run in CI on every push.

## License

MIT
