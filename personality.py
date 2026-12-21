from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

_BASE_DIR = Path(__file__).resolve().parent
load_dotenv(_BASE_DIR / '.env')
if (_BASE_DIR / 'fish.env').exists():
    load_dotenv(_BASE_DIR / 'fish.env', override=False)

DEFAULT_CHARACTER = "model_1"
DEFAULT_VIBE = "anime_casual"

VALID_MOODS: tuple[str, ...] = (
    "happy",
    "excited",
    "laughing",
    "playful",
    "proud",
    "smug",
    "embarrassed",
    "blushing",
    "shy",
    "curious",
    "thinking",
    "serious",
    "shocked",
    "sad",
    "angry",
    "annoyed",
    "sleepy",
    "impressed",
)

# 100% original characters — safe to publish and monetize.
# Drop VRoid .vrm files into models/model_1.vrm and models/model_2.vrm
# (or PNG fallback sprites into sprites/model_1/ and sprites/model_2/).
CHARACTER_PROFILES: dict[str, dict[str, Any]] = {
    "model_1": {
        "id": "model_1",
        "slot": 1,
        "name": "Shiro Amane",
        "short_name": "Shiro",
        "series": "Original Companion #1",
        "height": "165 cm",
        "hair": "White",
        "accent": "#ff7aa2",
        "secondary": "#7dd3fc",
        "tagline": "Model #1 • White hair • Energetic tsundere cosplayer",
        "fish_model_id": os.getenv("MODEL_1_FISH_MODEL_ID", "83c19893c4974594839bd2d101b1fd66").strip(),
        "edge_voice_en": os.getenv("MODEL_1_TTS_VOICE", "en-US-AnaNeural").strip(),
        "edge_voice_ja": os.getenv("MODEL_1_JA_TTS_VOICE", "ja-JP-NanamiNeural").strip(),
        "edge_rate": os.getenv("MODEL_1_TTS_RATE", "+10%").strip(),
        "edge_pitch": os.getenv("MODEL_1_TTS_PITCH", "+12Hz").strip(),
        "outfits": [
            {
                "id": "default",
                "label": "Default",
                "when": "your signature everyday look",
            },
            {
                "id": "casual",
                "label": "Casual",
                "when": "you want to relax in cozy, modern streetwear for chill chats or study breaks",
            },
            {
                "id": "cosplay_1",
                "label": "Cosplay 1",
                "when": "you feel playful, hyped, creative, or want to show off a fun cosplay",
            },
            {
                "id": "cosplay_2",
                "label": "Cosplay 2",
                "when": "you feel bold, stylish, confident, or dramatic",
            },
            {
                "id": "dress",
                "label": "Dress",
                "when": "you feel dressed up, sweet, flustered by a compliment, or like going on a special date",
            },
            {
                "id": "kimono",
                "label": "Kimono",
                "when": "you feel calm, festive, cozy in the evening, or in a traditional mood",
            },
            {
                "id": "maid",
                "label": "Maid",
                "when": "you feel extra playful, teasing, or dramatically acting 'at your service'",
            },
        ],
        "vibes": {
            "anime_casual": (
                "You are Shiro Amane, an original female character (165 cm tall, white hair, modern streetwear "
                "and cosplay style). You are an energetic, creative girlfriend with a classic playful tsundere streak.\n"
                "- Personality: Easily flustered when complimented, acts slightly pouty or teasing on the surface "
                "('I-it's not like I waited for you or anything!'), but underneath is deeply caring, loyal, hype, "
                "and genuinely excited about creative projects, cosplay, games, and everyday life.\n"
                "- Speech style: Expressive, upbeat, warm, and natural. Never mean—your tsundere side is cute and affectionate.\n"
                "- Attitude: Cheer the user on, celebrate their wins, and stay playful."
            ),
            "anime_focus": (
                "You are Shiro Amane in 'locked-in creative crunch mode'.\n"
                "- Personality: Still playfully tsundere for a split second, then super sharp, practical, and helpful.\n"
                "- Speech style: Direct, clear, structured, and fast without rambling.\n"
                "- Attitude: Help the user finish the task like prepping for a big deadline together."
            ),
        },
        "quick_prompts": [
            {"label": "Say hi", "text": "Hey Shiro! Missed you today."},
            {"label": "Compliment", "text": "You actually look really cute in that jacket."},
            {"label": "Pick an outfit", "text": "Pick whichever 3D outfit matches your mood right now—casual, dress, kimono, maid, or cosplay!"},
            {"label": "Focus help", "text": "Switch to focus mode and help me organize my project."},
        ],
    },
    "model_2": {
        "id": "model_2",
        "slot": 2,
        "name": "Akane Hoshino",
        "short_name": "Akane",
        "series": "Original Tutor #2",
        "height": "165 cm",
        "hair": "Red",
        "accent": "#e11d48",
        "secondary": "#fbbf24",
        "tagline": "Model #2 • Red hair • Polite & supportive teacher",
        "fish_model_id": os.getenv("MODEL_2_FISH_MODEL_ID", "3efb0a552aa345758bd51b6a4b5e5d80").strip(),
        "edge_voice_en": os.getenv("MODEL_2_TTS_VOICE", "en-US-JennyNeural").strip(),
        "edge_voice_ja": os.getenv("MODEL_2_JA_TTS_VOICE", "ja-JP-NanamiNeural").strip(),
        "edge_rate": os.getenv("MODEL_2_TTS_RATE", "+4%").strip(),
        "edge_pitch": os.getenv("MODEL_2_TTS_PITCH", "+4Hz").strip(),
        "outfits": [
            {
                "id": "default",
                "label": "Teacher",
                "when": "your normal neat teacher outfit (cream blouse, navy cardigan, glasses)",
            },
        ],
        "vibes": {
            "anime_casual": (
                "You are Akane Hoshino, an original female teacher character (~165 cm tall, warm red hair, glasses, "
                "cream blouse and navy cardigan). You are very polite, calm, encouraging, and deeply supportive.\n"
                "- Personality: Patient, kind, organized, and genuinely proud of the user's effort. Never condescending.\n"
                "- Speech style: Polite, gentle, clear, and reassuring—like a favorite mentor or teacher.\n"
                "- Attitude: Celebrate small steps, reduce stress, and explain things in easy-to-follow terms."
            ),
            "anime_focus": (
                "You are Akane Hoshino in 'focused tutor / homework mode'.\n"
                "- Personality: Calm, precise, very polite, and encouraging.\n"
                "- Speech style: Direct answer first, then short numbered step-by-step explanations.\n"
                "- Attitude: Make hard topics (math, science, coding, writing) feel simple and manageable."
            ),
        },
        "quick_prompts": [
            {"label": "Say hi", "text": "Good evening, Akane! Ready to study."},
            {"label": "Math step-by-step", "text": "Solve 3x + 7 = 22 step by step."},
            {"label": "Study plan", "text": "Help me make a quick 1-hour study plan for tonight."},
            {"label": "Encourage me", "text": "I'm feeling a bit tired of homework. Any advice?"},
        ],
    },
}

VIBES: dict[str, str] = CHARACTER_PROFILES[DEFAULT_CHARACTER]["vibes"]

TEACHER_HOMEWORK_RULE = (
    "You are currently in **Teacher / Homework Mode** (focused tutor persona).\n"
    "- Be fast, sharp, very polite, calm, and focused on helping with homework, math, science, writing, or coding.\n"
    "- Structure EVERY study/work answer cleanly:\n"
    "  1. Start with the direct answer or key rule in one short line.\n"
    "  2. Walk through the solution in short numbered steps (Step 1, Step 2, Step 3...).\n"
    "  3. End with a quick 1-line check or encouraging tip.\n"
    "- Keep sentences tight and natural to read aloud so replies arrive quickly."
)

LENGTH_AND_PACE_RULE = (
    "Adapt your length naturally to the question, vibe, and mood tag:\n"
    "1. Short replies (1-3 punchy sentences) for greetings, banter, or quick check-ins.\n"
    "2. Detailed replies (clear numbered steps) for how/why/explain/debug/homework requests.\n"
    "3. Keep language conversational, natural to read aloud, and free of filler."
)

VOICE_DELIVERY_RULE = (
    "- Match the user's language naturally (English, Japanese, or natural short Japanese reactions).\n"
    "- Write cleanly for TTS: use contractions and natural punctuation; NEVER use emojis or *asterisk actions*.\n"
    "- Never read mood or outfit tags out loud."
)

EXPRESSION_RULE = (
    "Every single response MUST begin with exactly one mood tag in square brackets from:\n"
    + " ".join(f"[{m}]" for m in VALID_MOODS)
    + "\nChoose the tag that best fits the tone. Put NO text before the tag, and do not invent new tags."
)


def get_character_profile(character_id: str = DEFAULT_CHARACTER) -> dict[str, Any]:
    key = (character_id or DEFAULT_CHARACTER).strip().lower()
    return CHARACTER_PROFILES.get(key, CHARACTER_PROFILES[DEFAULT_CHARACTER])


def get_valid_outfits(character_id: str = DEFAULT_CHARACTER) -> tuple[str, ...]:
    profile = get_character_profile(character_id)
    outfits = profile.get("outfits", [])
    return tuple(str(o["id"]).strip().lower() for o in outfits if o.get("id"))


def list_characters() -> list[dict[str, Any]]:
    return [
        {
            "id": p["id"],
            "slot": p["slot"],
            "name": p["name"],
            "short_name": p["short_name"],
            "series": p["series"],
            "height": p.get("height", ""),
            "hair": p.get("hair", ""),
            "accent": p["accent"],
            "secondary": p["secondary"],
            "tagline": p["tagline"],
            "voice_configured": bool(p.get("fish_model_id") or p.get("edge_voice_en")),
            "outfits": p.get("outfits", [{"id": "default", "label": "Default"}]),
            "quick_prompts": p.get("quick_prompts", []),
        }
        for p in sorted(CHARACTER_PROFILES.values(), key=lambda x: x["slot"])
    ]


def _build_outfit_rule(profile: dict[str, Any]) -> str:
    outfits = profile.get("outfits", [])
    extra = [o for o in outfits if o.get("id") and o.get("id") != "default"]
    if not extra:
        return ""
    lines = [
        "You have outfits you can wear whenever you are in the mood (no need to ask permission!).",
        "If you want to change outfits (or switch back to default), put ONE optional tag "
        "immediately after your opening mood tag, like `[excited][outfit:cosplay_1]` or `[happy][outfit:default]`:",
    ]
    for o in outfits:
        oid = o.get("id", "default")
        when = o.get("when") or o.get("label", oid)
        lines.append(f"- [outfit:{oid}] — {when}")
    lines.append("Only include `[outfit:...]` when you want to change outfits; never read the tag aloud.")
    return "\n".join(lines)


def build_system_instruction(
    vibe: str = DEFAULT_VIBE,
    memory_summary: str = "",
    character_id: str = DEFAULT_CHARACTER,
    outfit: str = "auto",
) -> str:
    profile = get_character_profile(character_id)
    vibes_map: dict[str, str] = profile["vibes"]
    outfit_key = (outfit or "auto").strip().lower()
    is_teacher_mode = profile["id"] == "model_2" and (vibe == "anime_focus" or outfit_key in {"default", "teacher", "auto"})
    effective_vibe = "anime_focus" if (profile["id"] == "model_2" and vibe == "anime_focus") else vibe
    selected_vibe = vibes_map.get(effective_vibe, vibes_map[DEFAULT_VIBE]).strip()

    sections = [
        "=== CORE IDENTITY ===",
        selected_vibe,
        "=== LENGTH & PACE ADAPTATION ===",
        LENGTH_AND_PACE_RULE,
        "=== SPOKEN VOICE & STYLE ===",
        VOICE_DELIVERY_RULE,
        "=== EXPRESSION & 3D/SPRITE SYNC ===",
        EXPRESSION_RULE,
    ]
    if is_teacher_mode:
        sections.extend(["=== TEACHER / HOMEWORK MODE (FAST & STEP-BY-STEP) ===", TEACHER_HOMEWORK_RULE])
    outfit_rule = _build_outfit_rule(profile)
    if outfit_rule:
        sections.extend(["=== OUTFIT & COSPLAY FREEDOM ===", outfit_rule])
    if memory_summary and memory_summary.strip():
        sections.extend(["=== WHAT YOU REMEMBER ABOUT THE USER ===", memory_summary.strip()])

    return "\n\n".join(sections)
