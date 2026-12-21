from __future__ import annotations

import asyncio
import base64
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv
import httpx

from personality import DEFAULT_CHARACTER, get_character_profile

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
if (BASE_DIR / "fish.env").exists():
    load_dotenv(BASE_DIR / "fish.env", override=False)

REFS_DIR = Path(os.getenv("MARIN_REFS_DIR", str(BASE_DIR / "refs"))).resolve()
FISH_API_KEY = os.getenv("FISH_API_KEY", "").strip()
FISH_ENGINE_MODEL = os.getenv("MARIN_FISH_MODEL", "s3-pro").strip()
FISH_TTS_URL = os.getenv(
    "MARIN_FISH_URL",
    "https://api.fish.audio/v1/tts" if FISH_API_KEY else "http://127.0.0.1:8080/v1/tts",
).strip()
AUDIO_PROVIDER = os.getenv("AUDIO_PROVIDER", os.getenv("MARIN_AUDIO_PROVIDER", "fish")).strip().lower()

MOOD_FISH_TAGS: dict[str, str] = {
    "happy": "[happy]",
    "excited": "[excited]",
    "laughing": "[laughing]",
    "playful": "[delight]",
    "proud": "[happy]",
    "smug": "[delight]",
    "embarrassed": "[embarrassed]",
    "blushing": "[embarrassed]",
    "shy": "[nervous]",
    "curious": "",
    "thinking": "",
    "serious": "",
    "shocked": "[shocked]",
    "sad": "[sad]",
    "angry": "[angry]",
    "sleepy": "[tired]",
    "annoyed": "[angry]",
    "impressed": "[excited]",
}

MOOD_VOICE_STYLES: dict[str, tuple[str, str]] = {
    "happy": ("+14%", "+16Hz"),
    "excited": ("+18%", "+20Hz"),
    "laughing": ("+16%", "+18Hz"),
    "playful": ("+10%", "+14Hz"),
    "proud": ("+8%", "+12Hz"),
    "smug": ("+6%", "+10Hz"),
    "embarrassed": ("+10%", "+14Hz"),
    "blushing": ("+8%", "+16Hz"),
    "shy": ("-2%", "+10Hz"),
    "curious": ("+4%", "+8Hz"),
    "thinking": ("-4%", "+4Hz"),
    "serious": ("-8%", "-4Hz"),
    "shocked": ("+18%", "+18Hz"),
    "sad": ("-10%", "-6Hz"),
    "angry": ("+12%", "+6Hz"),
    "sleepy": ("-14%", "-8Hz"),
    "annoyed": ("+6%", "+2Hz"),
    "impressed": ("+14%", "+14Hz"),
}

DEFAULT_WEB_AUDIO_PATH = Path(tempfile.gettempdir()) / "studio_web_reply.mp3"
DEFAULT_CLI_AUDIO_PATH = Path(tempfile.gettempdir()) / "studio_cli_reply.mp3"

_JP_CHAR_RE = re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF]")
_REF_B64_CACHE: dict[tuple[Path, float], str] = {}


def clean_text_for_tts(text: str) -> str:
    if not text:
        return ""
    no_actions = re.sub(r"\*[^*]+\*", " ", text)
    stripped = re.sub(
        r"[\U0001F1E0-\U0001F1FF\U0001F300-\U0001FAFF\U00002600-\U000027BF\u200D\uFE00-\uFE0F\U0001F3FB-\U0001F3FF]+",
        " ",
        no_actions,
    )
    cleaned = re.sub(r"\s+", " ", stripped)
    return re.sub(r"\s+([.!?])", r"\1", cleaned).strip()


def _get_cached_b64(wav_path: Path) -> str:
    key = (wav_path, wav_path.stat().st_mtime)
    cached = _REF_B64_CACHE.get(key)
    if cached is None:
        cached = base64.b64encode(wav_path.read_bytes()).decode("ascii")
        _REF_B64_CACHE[key] = cached
    return cached


def _resolve_reference_clip(mood: str, character_id: str) -> tuple[Path, str] | None:
    char_dir = REFS_DIR / character_id
    for folder in (char_dir, REFS_DIR):
        if not folder.is_dir():
            continue
        for candidate in (folder / f"{character_id}_{mood}.wav", folder / f"{mood}.wav", folder / f"{character_id}_happy.wav"):
            if candidate.is_file() and candidate.stat().st_size > 0:
                txt = candidate.with_suffix(".txt")
                ref_text = txt.read_text(encoding="utf-8").strip() if txt.is_file() else ""
                return candidate, ref_text
        for wav in sorted(folder.glob("*.wav")):
            if wav.stat().st_size > 0:
                txt = wav.with_suffix(".txt")
                ref_text = txt.read_text(encoding="utf-8").strip() if txt.is_file() else ""
                return wav, ref_text
    return None


async def _synth_fish_to_file(
    text: str,
    mood: str,
    output_path: Path,
    character_id: str,
    reference_id: str | None = None,
) -> bool:
    clean_text = clean_text_for_tts(text)
    if not clean_text or not FISH_TTS_URL:
        return False

    profile = get_character_profile(character_id)
    char_env_key = f"{profile['id'].upper()}_FISH_MODEL_ID"
    model_id = (
        reference_id
        or os.getenv(char_env_key, "").strip()
        or profile.get("fish_model_id")
        or ""
    ).strip()
    api_key = os.getenv("FISH_API_KEY", FISH_API_KEY).strip()
    tts_url = os.getenv(
        "MARIN_FISH_URL",
        "https://api.fish.audio/v1/tts" if api_key else FISH_TTS_URL,
    ).strip()

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if FISH_ENGINE_MODEL:
        headers["model"] = FISH_ENGINE_MODEL

    payload: dict[str, object] = {"format": "mp3", "normalize": True}

    if api_key and model_id:
        headers["Authorization"] = f"Bearer {api_key}"
        emotion_prefix = MOOD_FISH_TAGS.get(mood.lower(), "")
        payload["text"] = (
            f"{emotion_prefix} {clean_text}".strip()
            if emotion_prefix and not clean_text.startswith("[")
            else clean_text
        )
        payload["reference_id"] = model_id
    else:
        ref = _resolve_reference_clip(mood, profile["id"])
        if ref is None:
            print(f"[voice warn] Fish TTS skipped for {profile['id']}: missing FISH_API_KEY or reference clip.")
            return False
        wav_path, ref_text = ref
        payload["text"] = clean_text
        payload["references"] = [{"audio": _get_cached_b64(wav_path), "text": ref_text}]

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(tts_url, json=payload, headers=headers)
            if resp.status_code >= 400 or not resp.content:
                print(f"[voice warn] Fish TTS HTTP {resp.status_code} (character={profile['id']}, model_id={model_id})")
                return False
            output_path.write_bytes(resp.content)
            return output_path.stat().st_size > 0
    except Exception as exc:
        print(f"[voice warn] Fish TTS error ({profile['id']}): {type(exc).__name__}: {exc}")
        return False


async def _synth_edge_to_file(
    text: str,
    mood: str,
    output_path: Path,
    character_id: str,
) -> bool:
    clean_text = clean_text_for_tts(text)
    if not clean_text:
        return False

    profile = get_character_profile(character_id)
    default_rate = profile.get("edge_rate", "+10%")
    default_pitch = profile.get("edge_pitch", "+8Hz")
    rate, pitch = MOOD_VOICE_STYLES.get(mood.lower(), (default_rate, default_pitch))
    chosen_voice = (
        profile.get("edge_voice_ja", "ja-JP-NanamiNeural")
        if _JP_CHAR_RE.search(clean_text)
        else profile.get("edge_voice_en", "en-US-AnaNeural")
    )

    try:
        import edge_tts

        communicate = edge_tts.Communicate(text=clean_text, voice=chosen_voice, rate=rate, pitch=pitch)
        await communicate.save(str(output_path))
        return output_path.exists() and output_path.stat().st_size > 0
    except Exception as exc:
        print(f"[voice warn] Edge-TTS failed ({chosen_voice}): {type(exc).__name__}: {exc}")
        return False


async def synthesize_to_file(
    text: str,
    mood: str = "happy",
    output_path: Path = DEFAULT_WEB_AUDIO_PATH,
    provider: str | None = None,
    character_id: str = DEFAULT_CHARACTER,
    reference_id: str | None = None,
) -> bool:
    chosen = (provider or AUDIO_PROVIDER).strip().lower()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if chosen in {"fish", "fish_speech", "rvc", "custom"}:
        if await _synth_fish_to_file(text, mood, output_path, character_id, reference_id):
            return True
        print(f"[voice warn] Fish TTS failed for {character_id}; falling back to Edge-TTS.")

    return await _synth_edge_to_file(text, mood, output_path, character_id)


def _play_audio_file(audio_path: Path) -> None:
    if not audio_path.exists():
        return
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(audio_path))
        elif sys.platform == "darwin":
            subprocess.Popen(["afplay", str(audio_path)])
        else:
            subprocess.Popen(["ffplay", "-nodisp", "-autoexit", str(audio_path)])
    except Exception as exc:
        print(f"[voice warn] Audio playback failed: {type(exc).__name__}: {exc}")


def speak_reply(
    text: str,
    mood: str = "happy",
    output_path: Path = DEFAULT_CLI_AUDIO_PATH,
    play: bool = True,
    enabled: bool = True,
    character_id: str = DEFAULT_CHARACTER,
) -> Path | None:
    if not enabled:
        return None
    try:
        ok = asyncio.run(synthesize_to_file(text=text, mood=mood, output_path=output_path, character_id=character_id))
    except RuntimeError:
        return None
    if not ok:
        return None
    if play:
        _play_audio_file(output_path)
    return output_path
