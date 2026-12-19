from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from avatar import resolve_outfit, resolve_sprite
import memory as memory_mod
from personality import (
    DEFAULT_CHARACTER,
    VALID_MOODS,
    build_system_instruction,
    get_character_profile,
    get_valid_outfits,
)
from voice import speak_reply

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
if (BASE_DIR / "fish.env").exists():
    load_dotenv(BASE_DIR / "fish.env", override=False)

PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"
FALLBACK_MODELS = [
    m.strip()
    for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",")
    if m.strip() and m.strip() != PRIMARY_MODEL
]
DEFAULT_MEMORY_PATH = BASE_DIR / "memory.json"
MAX_HISTORY_MESSAGES = 24

VALID_MOOD_SET = set(VALID_MOODS)
MOOD_PATTERN = re.compile(
    rf"^\s*\[({'|'.join(re.escape(m) for m in VALID_MOODS)})\]\s*",
    re.IGNORECASE,
)
OUTFIT_TAG_PATTERN = re.compile(r"\[outfit:([a-z0-9_\-]+)\]", re.IGNORECASE)


def _clean_display_text(text: str) -> str:
    text = OUTFIT_TAG_PATTERN.sub("", text)
    return re.sub(r"\*\*(.*?)\*\*", r"\1", text).replace("**", "").strip()


def parse_mood_outfit_and_text(
    raw_text: str,
    character_id: str = DEFAULT_CHARACTER,
    default_mood: str = "happy",
) -> tuple[str, str | None, str]:
    """Extract mood tag, optional [outfit:<id>] tag, and clean TTS-ready reply text."""
    if not raw_text:
        return default_mood, None, ""

    valid_outfits = set(get_valid_outfits(character_id))
    chosen_outfit: str | None = None
    outfit_match = OUTFIT_TAG_PATTERN.search(raw_text)
    if outfit_match:
        cand = outfit_match.group(1).strip().lower()
        if cand in valid_outfits:
            chosen_outfit = cand

    stripped = OUTFIT_TAG_PATTERN.sub("", raw_text).strip()

    match = MOOD_PATTERN.match(stripped)
    if match:
        mood = match.group(1).lower()
        cleaned = MOOD_PATTERN.sub("", stripped, count=1).strip()
        return mood, chosen_outfit, _clean_display_text(cleaned or stripped)

    for candidate in VALID_MOOD_SET:
        tag = f"[{candidate}]"
        if tag in stripped.lower():
            cleaned = re.sub(re.escape(tag), "", stripped, flags=re.IGNORECASE).strip()
            return candidate, chosen_outfit, _clean_display_text(cleaned)

    return default_mood, chosen_outfit, _clean_display_text(stripped)


def parse_mood_and_text(raw_text: str, default_mood: str = "happy") -> tuple[str, str]:
    """Backwards-compatible helper returning (mood, clean_text)."""
    mood, _, clean_text = parse_mood_outfit_and_text(raw_text, default_mood=default_mood)
    return mood, clean_text


def load_memory_context(memory_path: Path = DEFAULT_MEMORY_PATH) -> str:
    data = memory_mod.load_memory(memory_path)
    if not data.get("facts") and not data.get("recent_turns"):
        return ""
    try:
        return json.dumps(data, ensure_ascii=False, indent=2)[:2000]
    except TypeError:
        return str(data)[:2000]


def persist_turn_to_memory(
    user_message: str,
    reply_text: str,
    mood: str,
    vibe: str,
    character_id: str = DEFAULT_CHARACTER,
    memory_path: Path = DEFAULT_MEMORY_PATH,
) -> None:
    try:
        memory_mod.save_turn(
            user_message=user_message,
            reply_text=reply_text,
            mood=mood,
            vibe=vibe,
            character_id=character_id,
            path=memory_path,
        )
    except OSError as exc:
        print(f"[warn] Could not write {memory_path.name}: {exc}")


def _is_retryable_api_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in {408, 429, 500, 502, 503, 504}:
        return True
    msg = str(exc).upper()
    return any(t in msg for t in ("429", "RESOURCE_EXHAUSTED", "RATE LIMIT", "503", "UNAVAILABLE"))


def _generate_with_fallback(
    client: genai.Client,
    contents: list[types.Content],
    config: types.GenerateContentConfig,
) -> tuple[types.GenerateContentResponse | None, str]:
    models = [PRIMARY_MODEL, *FALLBACK_MODELS]
    last_error: Exception | None = None

    for idx, model_name in enumerate(models):
        try:
            return (
                client.models.generate_content(model=model_name, contents=contents, config=config),
                model_name,
            )
        except errors.ServerError as exc:
            last_error = exc
            if idx < len(models) - 1:
                time.sleep(min(1.0 * (2**idx), 4.0) + random.uniform(0.1, 0.5))
                continue
        except errors.APIError as exc:
            last_error = exc
            if _is_retryable_api_error(exc) and idx < len(models) - 1:
                time.sleep(min(1.5 * (2**idx), 5.0) + random.uniform(0.1, 0.5))
                continue
            break
        except Exception as exc:
            last_error = exc
            break

    return None, str(last_error) if last_error else "Unknown error"


def _classify_api_failure(err_text: str) -> tuple[str, str]:
    upper = (err_text or "").upper()
    if any(k in upper for k in ("404", "NOT_FOUND", "MODEL", "UNSUPPORTED")):
        return "MODEL_NAME", "Check GEMINI_MODEL and GEMINI_FALLBACK_MODELS in .env."
    if any(k in upper for k in ("429", "RESOURCE_EXHAUSTED", "QUOTA", "RATE LIMIT")):
        return "QUOTA_OR_RATE_LIMIT", "Rate or quota limit hit—wait a moment and retry."
    if any(k in upper for k in ("API_KEY", "API KEY", "PERMISSION_DENIED", "UNAUTHENTICATED", "401", "403")):
        return "API_KEY_OR_AUTH", "Verify GEMINI_API_KEY in .env."
    return "OTHER_OR_NETWORK", "Check network connectivity or server status."


def send_message_with_outfit(
    client: genai.Client,
    user_message: str,
    history: list[types.Content],
    vibe: str = "anime_casual",
    memory_summary: str = "",
    character_id: str = DEFAULT_CHARACTER,
    memory_path: Path = DEFAULT_MEMORY_PATH,
    voice_enabled: bool = False,
    outfit: str = "auto",
) -> tuple[str, str | None, str, Path]:
    """Generate reply and return (mood, chosen_outfit, clean_text, sprite_path)."""
    profile = get_character_profile(character_id)
    outfit_key = (outfit or "auto").strip().lower()
    is_teacher_mode = profile["id"] == "model_2"
    effective_vibe = "anime_focus" if is_teacher_mode else vibe
    system_instruction = build_system_instruction(
        vibe=effective_vibe,
        memory_summary=memory_summary,
        character_id=profile["id"],
        outfit=outfit_key,
    )
    user_turn = types.Content(role="user", parts=[types.Part.from_text(text=user_message)])
    if is_teacher_mode:
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.35,
            max_output_tokens=512,
        )
    else:
        config = types.GenerateContentConfig(system_instruction=system_instruction, temperature=0.85)

    response, last_err = _generate_with_fallback(
        client=client,
        contents=[*history[-MAX_HISTORY_MESSAGES:], user_turn],
        config=config,
    )

    if response is None:
        cause, hint = _classify_api_failure(last_err)
        print(f"[error] All models failed | cause={cause} | hint={hint} | detail={last_err}")
        friendly = {
            "QUOTA_OR_RATE_LIMIT": "Whoa, we hit a rate or quota limit. Give it a moment and try again!",
            "MODEL_NAME": "My model name looks off or unavailable right now. Check GEMINI_MODEL in .env.",
            "API_KEY_OR_AUTH": "There's an issue with GEMINI_API_KEY or permissions. Check your .env file.",
        }.get(cause, "The servers are slammed right now—give it a few seconds and try again!")
        mood = "thinking"
        sprite_path = resolve_sprite(mood, character_id=profile["id"])
        speak_reply(friendly, mood=mood, enabled=voice_enabled, character_id=profile["id"])
        return mood, None, friendly, sprite_path

    raw_reply = response.text or "[happy] Something glitched on my end—say that again?"
    mood, chosen_outfit, clean_text = parse_mood_outfit_and_text(raw_reply, character_id=profile["id"])
    outfit_path = resolve_outfit(chosen_outfit, character_id=profile["id"]) if chosen_outfit else None
    sprite_path = outfit_path or resolve_sprite(mood, character_id=profile["id"])
    speak_reply(clean_text, mood=mood, enabled=voice_enabled, character_id=profile["id"])

    history.append(user_turn)
    history.append(types.Content(role="model", parts=[types.Part.from_text(text=clean_text)]))
    if len(history) > MAX_HISTORY_MESSAGES:
        del history[:-MAX_HISTORY_MESSAGES]

    persist_turn_to_memory(
        user_message=user_message,
        reply_text=clean_text,
        mood=mood,
        vibe=vibe,
        character_id=profile["id"],
        memory_path=memory_path,
    )
    return mood, chosen_outfit, clean_text, sprite_path


def send_message_and_sync_avatar(
    client: genai.Client,
    user_message: str,
    history: list[types.Content],
    vibe: str = "anime_casual",
    memory_summary: str = "",
    character_id: str = DEFAULT_CHARACTER,
    memory_path: Path = DEFAULT_MEMORY_PATH,
    voice_enabled: bool = False,
) -> tuple[str, str, Path]:
    """Backwards-compatible wrapper returning (mood, clean_text, sprite_path)."""
    mood, _, clean_text, sprite_path = send_message_with_outfit(
        client=client,
        user_message=user_message,
        history=history,
        vibe=vibe,
        memory_summary=memory_summary,
        character_id=character_id,
        memory_path=memory_path,
        voice_enabled=voice_enabled,
    )
    return mood, clean_text, sprite_path


def run_chat_loop() -> None:
    character_id = DEFAULT_CHARACTER
    vibe = "anime_casual"
    voice_enabled = True
    histories: dict[str, list[types.Content]] = {}
    memory_summary = load_memory_context(DEFAULT_MEMORY_PATH)

    print(
        f"Multi-Character CLI ready! Model: {PRIMARY_MODEL} "
        "(/char marin | /char itsuki | /vibe casual | /vibe focus | /voice on | /voice off | /exit)"
    )

    with genai.Client() as client:
        while True:
            try:
                user_input = input(f"\nYou ({character_id}): ").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if not user_input:
                continue
            low = user_input.lower()
            if low in {"/exit", "/quit"}:
                break
            if low.startswith("/char "):
                character_id = get_character_profile(low.split(" ", 1)[1])["id"]
                print(f"[system] Switched to {character_id}.")
                continue
            if low == "/vibe casual":
                vibe = "anime_casual"
                continue
            if low == "/vibe focus":
                vibe = "anime_focus"
                continue
            if low == "/voice off":
                voice_enabled = False
                continue
            if low == "/voice on":
                voice_enabled = True
                continue

            history = histories.setdefault(character_id, [])
            mood, chosen_outfit, reply_text, sprite_path = send_message_with_outfit(
                client=client,
                user_message=user_input,
                history=history,
                vibe=vibe,
                memory_summary=memory_summary,
                character_id=character_id,
                memory_path=DEFAULT_MEMORY_PATH,
                voice_enabled=voice_enabled,
            )
            memory_summary = load_memory_context(DEFAULT_MEMORY_PATH)
            outfit_tag = f" [outfit:{chosen_outfit}]" if chosen_outfit else ""
            print(f"[{character_id}] [{mood}]{outfit_tag} [{sprite_path.name}]: {reply_text}")


if __name__ == "__main__":
    run_chat_loop()
