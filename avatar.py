from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SPRITE_DIR = BASE_DIR / "sprites"
MODELS_DIR = BASE_DIR / "models"

DEFAULT_MOOD = "happy"
DEFAULT_CHARACTER = "model_1"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
MODEL_EXTENSIONS = {".vrm", ".glb"}

MOOD_FALLBACKS: dict[str, list[str]] = {
    "happy": ["happy", "happy_1", "proud", "embarrassed", "smug", "portrait"],
    "excited": ["excited", "impressed", "laughing", "happy", "portrait"],
    "laughing": ["laughing", "excited", "happy", "playful", "portrait"],
    "playful": ["playful", "smug", "happy", "excited", "portrait"],
    "proud": ["proud", "impressed", "happy", "smug", "portrait"],
    "smug": ["smug", "playful", "happy", "portrait"],
    "embarrassed": ["embarrassed", "blushing", "shy", "happy_1", "happy", "portrait"],
    "blushing": ["blushing", "embarrassed", "shy", "happy", "portrait"],
    "shy": ["shy", "blushing", "embarrassed", "thinking", "portrait"],
    "curious": ["curious", "thinking", "impressed", "portrait"],
    "thinking": ["thinking", "curious", "serious", "sad", "portrait"],
    "serious": ["serious", "thinking", "portrait"],
    "shocked": ["shocked", "excited", "angry", "portrait"],
    "sad": ["sad", "serious", "thinking", "portrait"],
    "angry": ["angry", "annoyed", "serious", "portrait"],
    "sleepy": ["sleepy", "thinking", "sad", "portrait"],
    "annoyed": ["annoyed", "angry", "serious", "portrait"],
    "impressed": ["impressed", "excited", "proud", "happy", "portrait"],
}


MODEL_ALIASES: dict[str, tuple[str, ...]] = {
    "model_1": ("model_1", "shiro", "shiro_amane"),
    "model_2": ("model_2", "akane", "akane_hoshino"),
}

# Maps character_id -> outfit_id -> candidate filenames (without extension) inside models/
OUTFIT_VRM_ALIASES: dict[str, dict[str, tuple[str, ...]]] = {
    "model_1": {
        "default": ("shiro", "model_1", "shiro_default"),
        "casual": ("shiro_casual", "model_1_casual"),
        "cosplay_1": ("shiro_cosplay_1", "model_1_cosplay_1"),
        "cosplay_2": ("shiro_cosplay_2", "model_1_cosplay_2"),
        "dress": ("shiro_dress", "model_1_dress"),
        "kimono": ("shiro_kimano", "shiro_kimono", "model_1_kimono"),
        "maid": ("shiro_maid", "model_1_maid"),
    },
    "model_2": {
        "default": ("akane", "model_2", "akane_default"),
    },
}


def resolve_vrm_model(character_id: str = DEFAULT_CHARACTER, outfit_id: str | None = None) -> Path | None:
    """Locate a 3D avatar model (.vrm or .glb) for the character and optional outfit."""
    char_key = (character_id or DEFAULT_CHARACTER).strip().lower()
    if not MODELS_DIR.is_dir():
        return None

    outfit_key = (outfit_id or "").strip().lower().replace(" ", "_").replace("-", "_")
    char_outfits = OUTFIT_VRM_ALIASES.get(char_key, {})

    candidate_stems: list[str] = []
    if outfit_key and outfit_key not in {"auto", "none", "default"}:
        candidate_stems.extend(char_outfits.get(outfit_key, ()))
        for alias in MODEL_ALIASES.get(char_key, (char_key,)):
            candidate_stems.append(f"{alias}_{outfit_key}")

    # Default / base character fallback
    candidate_stems.extend(char_outfits.get("default", ()))
    candidate_stems.extend(MODEL_ALIASES.get(char_key, (char_key,)))

    seen: set[str] = set()
    ordered = [s for s in candidate_stems if not (s in seen or seen.add(s))]

    for stem in ordered:
        for ext in (".vrm", ".glb"):
            direct = MODELS_DIR / f"{stem}{ext}"
            if direct.is_file():
                return direct

    stem_set = set(ordered)
    for item in sorted(MODELS_DIR.iterdir()):
        if item.is_file() and item.suffix.lower() in MODEL_EXTENSIONS and item.stem.lower() in stem_set:
            return item
    return None


def list_vrm_outfits(character_id: str = DEFAULT_CHARACTER) -> dict[str, Path]:
    """Return {outfit_id: Path} for every 3D outfit model available on disk for a character."""
    char_key = (character_id or DEFAULT_CHARACTER).strip().lower()
    outfits: dict[str, Path] = {}
    if not MODELS_DIR.is_dir():
        return outfits

    char_outfits = OUTFIT_VRM_ALIASES.get(char_key, {})
    for oid, stems in char_outfits.items():
        if oid == "default":
            continue
        for stem in stems:
            found = None
            for ext in (".vrm", ".glb"):
                p = MODELS_DIR / f"{stem}{ext}"
                if p.is_file():
                    found = p
                    break
            if found:
                outfits[oid] = found
                break
    return outfits


def _candidate_dirs(character_id: str) -> list[Path]:
    key = (character_id or DEFAULT_CHARACTER).strip().lower()
    dirs = [
        SPRITE_DIR / key,
        SPRITE_DIR / "sprites" / key,
    ]
    if key == DEFAULT_CHARACTER:
        dirs.extend([SPRITE_DIR / "sprites", SPRITE_DIR])
    return dirs


def _index_images(folder: Path, character_id: str) -> dict[str, Path]:
    index: dict[str, Path] = {}
    if not folder.is_dir():
        return index
    prefix = f"{character_id.lower()}_"
    for item in sorted(folder.iterdir()):
        if not item.is_file() or item.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        stem = item.stem.lower()
        index.setdefault(stem, item)
        if stem.startswith(prefix):
            index.setdefault(stem[len(prefix):], item)
    return index


def resolve_sprite(mood: str, character_id: str = DEFAULT_CHARACTER) -> Path:
    char_key = (character_id or DEFAULT_CHARACTER).strip().lower()
    mood_key = (mood or DEFAULT_MOOD).strip().lower()
    candidates = [mood_key, *MOOD_FALLBACKS.get(mood_key, []), DEFAULT_MOOD, "portrait"]
    seen: set[str] = set()
    ordered = [c for c in candidates if not (c in seen or seen.add(c))]

    for folder in _candidate_dirs(char_key):
        index = _index_images(folder, char_key)
        if not index:
            continue
        for name in ordered:
            for key in (name, f"{char_key}_{name}"):
                if key in index:
                    return index[key]
        if folder.name.lower() == char_key:
            return next(iter(index.values()))

    return SPRITE_DIR / char_key / f"{mood_key}.png"


def resolve_outfit(outfit_id: str | None, character_id: str = DEFAULT_CHARACTER) -> Path | None:
    char_key = (character_id or DEFAULT_CHARACTER).strip().lower()
    outfit_key = (outfit_id or "").strip().lower().replace(" ", "_").replace("-", "_")
    if not outfit_key or outfit_key in {"default", "auto", "none"}:
        return None
    for folder in _candidate_dirs(char_key):
        index = _index_images(folder, char_key)
        for key in (outfit_key, f"{char_key}_{outfit_key}"):
            if key in index:
                return index[key]
    return None
