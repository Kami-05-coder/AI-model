from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

MEMORY_FILE = Path(__file__).resolve().parent / "memory.json"
MAX_RECENT_TURNS = 30


def load_memory(path: Path = MEMORY_FILE) -> dict:
    """Load structured memory from JSON, returning safe defaults if missing or corrupt."""
    default: dict = {"facts": [], "recent_turns": []}
    if not path.is_file():
        return default
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default

    if isinstance(data, dict):
        facts = data.get("facts")
        turns = data.get("recent_turns")
        return {
            "facts": facts if isinstance(facts, list) else [],
            "recent_turns": turns if isinstance(turns, list) else [],
        }
    if isinstance(data, list):
        return {"facts": [], "recent_turns": data[-MAX_RECENT_TURNS:]}
    return default


def save_memory(data: dict, path: Path = MEMORY_FILE) -> None:
    """Persist structured memory safely to JSON."""
    payload = {
        "facts": data.get("facts", []) if isinstance(data, dict) else [],
        "recent_turns": (
            data.get("recent_turns", [])[-MAX_RECENT_TURNS:]
            if isinstance(data, dict)
            else []
        ),
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def add_fact(fact: str, path: Path = MEMORY_FILE) -> dict:
    clean = fact.strip()
    data = load_memory(path)
    if clean and clean not in data["facts"]:
        data["facts"].append(clean)
        save_memory(data, path)
    return data


def save_turn(
    user_message: str,
    reply_text: str,
    mood: str = "happy",
    vibe: str = "anime_casual",
    character_id: str = "model_1",
    path: Path = MEMORY_FILE,
) -> dict:
    data = load_memory(path)
    data["recent_turns"].append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "character": character_id,
            "vibe": vibe,
            "mood": mood,
            "user": user_message,
            "reply": reply_text,
        }
    )
    data["recent_turns"] = data["recent_turns"][-MAX_RECENT_TURNS:]
    save_memory(data, path)
    return data
