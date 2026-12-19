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
    "happy": ["happy", "happy_1", "embarrassed", "smug", "portrait"],
    "excited": ["excited", "impressed", "happy", "happy_1", "portrait"],
    "smug": ["smug", "happy", "happy_1", "portrait"],
    "embarrassed": ["embarrassed", "happy_1", "happy", "portrait"],
    "thinking": ["thinking", "serious", "sad", "portrait"],
    "serious": ["serious", "thinking", "portrait"],
    "shocked": ["shocked", "excited", "angry", "portrait"],
    "sad": ["sad", "serious", "thinking", "portrait"],
    "angry": ["angry", "annoyed", "serious", "portrait"],
    "sleepy": ["sleepy", "thinking", "sad", "portrait"],
    "annoyed": ["annoyed", "angry", "serious", "portrait"],
    "impressed": ["impressed", "excited", "happy", "portrait"],
}


MODEL_ALIASES: dict[str, tuple[str, ...]] = {
    "model_1": ("model_1", "shiro", "shiro_amane"),
    "model_2": ("model_2", "akane", "akane_hoshino"),
}


def resolve_vrm_model(character_id: str = DEFAULT_CHARACTER) -> Path | None:
    """Locate a 3D avatar model in models/<character_id>.vrm (or .glb), supporting character name aliases."""
    char_key = (character_id or DEFAULT_CHARACTER).strip().lower()
    if not MODELS_DIR.is_dir():
        return None
    aliases = MODEL_ALIASES.get(char_key, (char_key,))
    for alias in aliases:
        for ext in (".vrm", ".glb"):
            direct = MODELS_DIR / f"{alias}{ext}"
            if direct.is_file():
                return direct
    alias_set = set(aliases)
    for item in sorted(MODELS_DIR.iterdir()):
        if item.is_file() and item.suffix.lower() in MODEL_EXTENSIONS and item.stem.lower() in alias_set:
            return item
    return None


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