"""Collect the per-storyboard outputs of a generate run into one results file and README figures.

    python eval/summarize_runs.py --runs out --demo sb02_fox

Reads out/<storyboard>/metrics.json (written by animgen.pipeline) and writes
  eval/results/cpu_run.json         every number below, per storyboard and character
  docs/figures/*.png|gif             baseline vs LoRA keyframes, reference selection, the film
and prints the markdown table used in the README.
"""
import argparse
import json
import shutil
import statistics
from pathlib import Path

from PIL import Image

from animgen.animate.assemble import contact_sheet


def collect(runs: Path):
    rows, clip_plain, clip_lora, settings = [], [], [], None
    for m_path in sorted(runs.glob("sb*/metrics.json")):
        m = json.loads(m_path.read_text())
        sb = m_path.parent.name
        settings = settings or m.get("settings")
        if "plain" not in m or "lora" not in m:
            print(f"skip {sb}: incomplete")
            continue
        clip_plain += list(m["plain"]["clip_per_shot"].values())
        clip_lora += list(m["lora"]["clip_per_shot"].values())
        for cid, base in m["plain"]["identity"].items():
            lora = m["lora"]["identity"].get(cid)
            if base is None or lora is None:
                continue
            ref = m.get("references", {}).get(cid, {})
            rows.append({"storyboard": sb, "character": cid, "baseline": base, "lora": lora,
                         "refs_all": ref.get("dino_mean_all_candidates"),
                         "refs_selected": ref.get("dino_mean_selected")})
    return rows, clip_plain, clip_lora, settings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="out")
    ap.add_argument("--demo", default="sb02_fox")
    ap.add_argument("--out", default="eval/results/cpu_run.json")
    ap.add_argument("--figures", default="docs/figures")
    a = ap.parse_args()
    runs, figs = Path(a.runs), Path(a.figures)
    rows, cp, cl, settings = collect(runs)

    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    wins = sum(r["lora"] > r["baseline"] for r in rows)
    summary = {
        "settings": settings,
        "n_storyboards": len({r["storyboard"] for r in rows}),
        "n_characters": len(rows),
        "n_shots": len(cp),
        "identity_baseline": mean([r["baseline"] for r in rows]),
        "identity_lora": mean([r["lora"] for r in rows]),
        "identity_wins": wins,
        "identity_median_gain": statistics.median([r["lora"] - r["baseline"] for r in rows]) if rows else None,
        "clip_baseline": mean(cp),
        "clip_lora": mean(cl),
        "refs_all": mean([r["refs_all"] for r in rows if r["refs_all"] is not None]),
        "refs_selected": mean([r["refs_selected"] for r in rows if r["refs_selected"] is not None]),
        "per_character": rows,
    }
    demo = runs / a.demo
    dm = json.loads((demo / "metrics.json").read_text()) if (demo / "metrics.json").exists() else {}
    if "animation" in dm:
        summary["animation"] = {k: dm["animation"][k] for k in
                                ("consecutive_mean", "to_first_mean", "film_frames", "fps")}
        summary["animation"]["per_shot"] = dm["animation"]["temporal"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(summary, indent=2))

    # figures
    figs.mkdir(parents=True, exist_ok=True)
    sb = json.loads((demo / "storyboard.json").read_text())
    shots = [s["id"] for sc in sb["scenes"] for s in sc["shots"]]
    load = lambda p: Image.open(p).convert("RGB")  # noqa: E731
    contact_sheet([[load(demo / "plain" / f"{s}.png") for s in shots],
                   [load(demo / "lora" / f"{s}.png") for s in shots]]).save(figs / f"{a.demo}_baseline_vs_lora.png")
    for ch in sb["characters"]:
        cdir = demo / "characters" / ch["id"]
        if (cdir / "selected.json").exists():
            cands = sorted(cdir.glob("candidates/cand_*.png"))
            contact_sheet([[load(p) for p in cands]], cell=192).save(figs / f"{a.demo}_{ch['id']}_candidates.png")
    for name in ("film.gif", "film.mp4"):
        if (demo / "anim" / name).exists():
            shutil.copy(demo / "anim" / name, figs / f"{a.demo}_{name}")

    f = lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)  # noqa: E731
    print(f"| Method | CLIPScore | DINOv2 identity |\n|---|---|---|\n"
          f"| Plain SD 1.5, prompt only | {summary['clip_baseline']:.2f} | {f(summary['identity_baseline'])} |\n"
          f"| + character LoRA (DreamBooth) | {summary['clip_lora']:.2f} | **{f(summary['identity_lora'])}** |")
    print(f"LoRA higher for {wins}/{len(rows)} characters; median gain {summary['identity_median_gain']:+.3f}")
    if "animation" in summary:
        print("animation:", {k: v for k, v in summary["animation"].items() if k != "per_shot"})


if __name__ == "__main__":
    main()
