NEGATIVE_PROMPT = "blurry, low quality, deformed, extra limbs, text, watermark"
MAX_TOKENS = 75   # CLIP context is 77 including start and end tokens

_tok = None


def set_tokenizer(tokenizer) -> None:
    """Use this tokenizer for counting (e.g. pipe.tokenizer), instead of downloading one."""
    global _tok
    _tok = tokenizer


def n_tokens(text: str) -> int:
    global _tok
    if _tok is None:
        from transformers import CLIPTokenizer
        _tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    return len(_tok(text, add_special_tokens=False).input_ids)


def build_shot_prompt(sb, scene, shot, triggers: dict | None = None) -> str:
    """Shared prompt rule for every method. Order: style, characters, action, setting.

    triggers maps character id -> trigger word of its LoRA (e.g. {"foxy": "zqfoxy"}); the
    trigger is put in front of that character's appearance. Without triggers the prompt is
    exactly the baseline prompt, so methods differ only in the trigger words.

    If over the CLIP limit, trim words from setting, then style, then action. Character
    descriptions and triggers are never trimmed.
    """
    triggers = triggers or {}
    chars = {c.id: c for c in sb.characters}

    def describe(cid):
        t = triggers.get(cid)
        return f"{t} {chars[cid].appearance}" if t else chars[cid].appearance

    parts = {
        "style": sb.style,
        "chars": ", ".join(describe(c) for c in shot.characters),
        "desc": shot.description,
        "setting": scene.setting,
    }

    def join():
        return ", ".join(parts[k] for k in ["style", "chars", "desc", "setting"] if parts[k])

    for key in ["setting", "style", "desc"]:
        while n_tokens(join()) > MAX_TOKENS and parts[key].split():
            parts[key] = " ".join(parts[key].split()[:-1])
    return join()
