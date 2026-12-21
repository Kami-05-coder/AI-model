from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from datetime import date
import hashlib
import hmac
import httpx
import os
import time
from pathlib import Path
from typing import Any
import json

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from avatar import IMAGE_EXTENSIONS, MODEL_EXTENSIONS, list_vrm_outfits, resolve_outfit, resolve_sprite, resolve_vrm_model
from main import (
    DEFAULT_MEMORY_PATH,
    FALLBACK_MODELS,
    PRIMARY_MODEL,
    load_memory_context,
    send_message_with_outfit,
)
from personality import (
    DEFAULT_CHARACTER,
    VALID_MOODS,
    get_character_profile,
    list_characters,
)
from voice import DEFAULT_WEB_AUDIO_PATH, synthesize_to_file

BASE_DIR = Path(__file__).resolve().parent
SPRITE_ROOT = (BASE_DIR / "sprites").resolve() if (BASE_DIR / "sprites").is_dir() else None
MODELS_ROOT = (BASE_DIR / "models").resolve() if (BASE_DIR / "models").is_dir() else None
PREVIEW_MOODS: list[str] = list(VALID_MOODS)


def _sprite_to_url(sprite_path: Path | str | None) -> str:
    if not sprite_path or SPRITE_ROOT is None:
        return ""
    p = Path(sprite_path).resolve()
    if not p.is_file() or p.suffix.lower() not in IMAGE_EXTENSIONS:
        return ""
    try:
        rel = p.relative_to(SPRITE_ROOT)
        return "/sprites/" + rel.as_posix()
    except ValueError:
        return ""


def _build_sprite_catalog(character_id: str) -> dict[str, str]:
    catalog: dict[str, str] = {}
    if SPRITE_ROOT is None:
        return catalog
    for mood in PREVIEW_MOODS:
        url = _sprite_to_url(resolve_sprite(mood, character_id=character_id))
        if url:
            catalog[mood] = url
    return catalog


def _build_outfit_catalog(character_id: str) -> dict[str, str]:
    catalog: dict[str, str] = {}
    if SPRITE_ROOT is None:
        return catalog
    profile = get_character_profile(character_id)
    for outfit in profile.get("outfits", []):
        oid = outfit.get("id", "default")
        if oid == "default":
            continue
        resolved = resolve_outfit(oid, character_id=character_id)
        url = _sprite_to_url(resolved)
        if url:
            catalog[oid] = url
    return catalog


def _read_memory_stats() -> dict[str, Any]:
    if not DEFAULT_MEMORY_PATH.is_file():
        return {"facts": [], "recent_turns_count": 0, "exists": False}
    try:
        data = json.loads(DEFAULT_MEMORY_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            facts = data.get("facts") if isinstance(data.get("facts"), list) else []
            turns = data.get("recent_turns") if isinstance(data.get("recent_turns"), list) else []
            return {"facts": [str(f) for f in facts], "recent_turns_count": len(turns), "exists": True}
    except (OSError, json.JSONDecodeError):
        pass
    return {"facts": [], "recent_turns_count": 0, "exists": True}


app = FastAPI(title="Multi-Character AI Studio UI", version="6.3.0")


@app.get("/sprites/{file_path:path}")
def serve_sprite(file_path: str):
    """Serve ONLY image files inside sprites/ — blocks .env, fish.env, .py, and .json."""
    if SPRITE_ROOT is None:
        raise HTTPException(status_code=404, detail="Sprites directory not found.")
    target = (SPRITE_ROOT / file_path).resolve()
    try:
        target.relative_to(SPRITE_ROOT)
    except ValueError:
        raise HTTPException(status_code=404, detail="Not found.")
    if not target.is_file() or target.suffix.lower() not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=404, detail="Not found.")
    return FileResponse(path=str(target))


def _model_to_url(character_id: str, outfit_id: str | None = None) -> str:
    p = resolve_vrm_model(character_id, outfit_id=outfit_id)
    if not p or MODELS_ROOT is None:
        return ""
    try:
        rel = p.resolve().relative_to(MODELS_ROOT)
        return "/models/" + rel.as_posix()
    except ValueError:
        return ""


def _build_vrm_outfit_catalog(character_id: str) -> dict[str, str]:
    catalog: dict[str, str] = {}
    if MODELS_ROOT is None:
        return catalog
    for oid, path in list_vrm_outfits(character_id).items():
        try:
            rel = path.resolve().relative_to(MODELS_ROOT)
            catalog[oid] = "/models/" + rel.as_posix()
        except ValueError:
            continue
    return catalog


@app.get("/models/{file_path:path}")
def serve_model(file_path: str):
    """Serve ONLY .vrm / .glb 3D model files inside models/."""
    if MODELS_ROOT is None:
        raise HTTPException(status_code=404, detail="Models directory not found.")
    target = (MODELS_ROOT / file_path).resolve()
    try:
        target.relative_to(MODELS_ROOT)
    except ValueError:
        raise HTTPException(status_code=404, detail="Not found.")
    if not target.is_file() or target.suffix.lower() not in MODEL_EXTENSIONS:
        raise HTTPException(status_code=404, detail="Not found.")
    return FileResponse(path=str(target), media_type="model/gltf-binary")


_client: genai.Client | None = None
_client_lock = asyncio.Lock()
_chat_lock = asyncio.Lock()
# Publishing / Quota Configuration (read from environment variables)
PUBLIC_MODE = os.getenv("PUBLIC_MODE", "false").strip().lower() in {"1", "true", "yes"}
FREE_DAILY_MESSAGES = max(1, int(os.getenv("FREE_DAILY_MESSAGES", "25")))
RATE_LIMIT_PER_MIN = max(1, int(os.getenv("RATE_LIMIT_PER_MIN", "12")))
PRO_CHECKOUT_URL = os.getenv("PRO_CHECKOUT_URL", "").strip()
PRO_ACCESS_CODE = os.getenv("PRO_ACCESS_CODE", "").strip()
GUMROAD_PRODUCT_ID = os.getenv("GUMROAD_PRODUCT_ID", "").strip()
GUMROAD_PRODUCT_PERMALINK = os.getenv("GUMROAD_PRODUCT_PERMALINK", "").strip()

# Isolated per-session chat histories: session_id -> {character_id -> list[Content]}
chat_histories: dict[str, dict[str, list[types.Content]]] = {}
_cached_memory: str | None = None
_daily_usage: dict[tuple[str, str], int] = defaultdict(int)  # (iso_date, client_key) -> count
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)
_unlocked_sessions: set[str] = set()


def _client_key(request: Request | None, session_id: str) -> str:
    ip = ""
    if request and request.client:
        ip = request.client.host or ""
    raw = f"{ip}:{session_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _check_and_bump_quota(client_key: str, session_id: str) -> tuple[bool, int, str]:
    """Returns (allowed, remaining_today, error_message)."""
    now = time.monotonic()
    bucket = _rate_buckets[client_key]
    while bucket and now - bucket[0] > 60.0:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_PER_MIN:
        return False, 0, f"Too many requests—please wait a moment ({RATE_LIMIT_PER_MIN}/min limit)."

    if session_id in _unlocked_sessions:
        bucket.append(now)
        return True, 9999, ""

    today = date.today().isoformat()
    key = (today, client_key)
    used = _daily_usage[key]
    if used >= FREE_DAILY_MESSAGES:
        return False, 0, f"You've reached today's free limit ({FREE_DAILY_MESSAGES} messages). Upgrade or support to keep chatting!"

    bucket.append(now)
    _daily_usage[key] = used + 1
    return True, max(0, FREE_DAILY_MESSAGES - _daily_usage[key]), ""


def _remaining_today(client_key: str, session_id: str) -> int:
    if session_id in _unlocked_sessions:
        return 9999
    today = date.today().isoformat()
    return max(0, FREE_DAILY_MESSAGES - _daily_usage[(today, client_key)])


async def _get_genai_client() -> genai.Client:
    global _client
    if _client is not None:
        return _client
    async with _client_lock:
        if _client is None:
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            _client = genai.Client(api_key=api_key) if api_key else genai.Client()
    return _client


def _get_memory(refresh: bool = False) -> str:
    global _cached_memory
    if refresh or _cached_memory is None:
        _cached_memory = load_memory_context(DEFAULT_MEMORY_PATH)
    return _cached_memory or ""


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    character_id: str = DEFAULT_CHARACTER
    vibe: str = "anime_casual"
    voice_enabled: bool = True
    outfit: str = "auto"
    session_id: str = "default"


class ResetRequest(BaseModel):
    character_id: str | None = None
    session_id: str = "default"


class UnlockRequest(BaseModel):
    code: str = Field(..., min_length=1, max_length=128)
    session_id: str = "default" 


def _render_studio_html() -> str:
    characters = list_characters()
    all_sprites = {c["id"]: _build_sprite_catalog(c["id"]) for c in characters}
    all_outfits = {c["id"]: _build_outfit_catalog(c["id"]) for c in characters}
    all_vrms = {c["id"]: _model_to_url(c["id"]) for c in characters}
    all_vrm_outfits = {c["id"]: _build_vrm_outfit_catalog(c["id"]) for c in characters}
    fallback_label = ", ".join(FALLBACK_MODELS) if FALLBACK_MODELS else "None"

    return f"""<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI Studio UI v6.3 — 3D VRM First — Multi-Character</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <div id="upgradeModal" class="fixed inset-0 z-50 hidden items-center justify-center bg-black/75 backdrop-blur-sm p-4" onclick="if(event.target===this) closeModal('upgradeModal')">
    <div class="bg-panel border border-white/15 rounded-2xl max-w-lg w-full p-6 shadow-2xl space-y-4">
      <div class="flex items-center justify-between border-b border-white/10 pb-3">
        <h3 class="text-base font-bold text-white">Plans &amp; Support</h3>
        <button type="button" onclick="closeModal('upgradeModal')" class="text-slate-400 hover:text-white text-lg cursor-pointer">&times;</button>
      </div>
      <div class="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
        <div class="p-4 rounded-xl bg-obsidian/70 border border-white/10 space-y-2">
          <div class="font-bold text-white text-sm">Free</div>
          <div class="text-slate-400">{FREE_DAILY_MESSAGES} messages / day</div>
          <ul class="text-slate-300 space-y-1 list-disc list-inside">
            <li>Both characters</li>
            <li>Auto cosplay &amp; Teacher mode</li>
            <li>Browser-local chat session</li>
          </ul>
        </div>
        <div class="p-4 rounded-xl bg-obsidian/70 border space-y-2" style="border-color: var(--char-accent);">
          <div class="font-bold text-white text-sm">Supporter / Pro</div>
          <div class="text-slate-300">Unlimited daily messages</div>
          <ul class="text-slate-300 space-y-1 list-disc list-inside">
            <li>Helps fund faster API hosting</li>
            <li>Priority speed &amp; higher limits</li>
            <li>Instant access code unlock</li>
          </ul>
          <div id="checkoutSlot" class="pt-2"></div>
        </div>
      </div>
      <div class="border-t border-white/10 pt-3 space-y-2">
        <label class="text-[11px] text-slate-400 block">Already have a Supporter access code?</label>
        <div class="flex gap-2">
          <input id="unlockCodeInput" type="text" placeholder="Enter access code..." class="flex-1 bg-obsidian border border-white/15 rounded-xl px-3 py-2 text-xs text-white" />
          <button type="button" onclick="redeemUnlockCode()" class="px-4 py-2 rounded-xl text-xs font-semibold text-white cursor-pointer" style="background: var(--char-accent);">Unlock</button>
        </div>
        <p id="unlockStatus" class="text-[11px] text-slate-400"></p>
      </div>
    </div>
  </div>

  <div id="infoModal" class="fixed inset-0 z-50 hidden items-center justify-center bg-black/75 backdrop-blur-sm p-4" onclick="if(event.target===this) closeModal('infoModal')">
    <div class="bg-panel border border-white/15 rounded-2xl max-w-md w-full p-6 shadow-2xl space-y-3 text-xs text-slate-300">
      <div class="flex items-center justify-between border-b border-white/10 pb-2">
        <h3 class="text-base font-bold text-white">About &amp; Disclaimer</h3>
        <button type="button" onclick="closeModal('infoModal')" class="text-slate-400 hover:text-white text-lg cursor-pointer">&times;</button>
      </div>
      <p>Responses are generated by AI and may occasionally be inaccurate. Please verify important homework or technical details.</p>
      <p>Each browser gets its own isolated chat session. Daily free limits protect server and API capacity.</p>
    </div>
  </div>

  <footer class="w-full text-center text-[11px] text-slate-500 py-2 border-t border-white/5">
    AI-generated replies • <button type="button" onclick="openModal('infoModal')" class="underline hover:text-slate-300 cursor-pointer">Disclaimer &amp; Privacy</button> • <button type="button" onclick="openUpgradeModal()" class="underline hover:text-slate-300 cursor-pointer">Support API Hosting</button>
  </footer>

  <script>
    tailwind.config = {{
      darkMode: 'class',
      theme: {{ extend: {{ fontFamily: {{ sans: ['Inter','sans-serif'], mono: ['JetBrains Mono','monospace'] }}, colors: {{ obsidian:'#0f111a', panel:'#161926', panelLight:'#1e2235' }} }} }}
    }};
  </script>
  <style>
    :root {{ --char-accent: #ff5c8a; --char-secondary: #ffd166; }}
    ::-webkit-scrollbar {{ width: 6px; height: 6px; }}
    ::-webkit-scrollbar-thumb {{ background: rgba(255,255,255,.18); border-radius: 9999px; }}
    @keyframes pop {{ 0%{{transform:scale(.96) translateY(4px)}} 55%{{transform:scale(1.02) translateY(-3px)}} 100%{{transform:scale(1) translateY(0)}} }}
    @keyframes idle {{ 0%,100%{{transform:translateY(0)}} 50%{{transform:translateY(-6px)}} }}
    .animate-pop {{ animation: pop .32s cubic-bezier(.22,1,.36,1); }}
    .animate-idle {{ animation: idle 4.2s ease-in-out infinite; }}
    .glass {{ background: rgba(22,25,38,.82); backdrop-filter: blur(16px); border: 1px solid rgba(255,255,255,.08); }}
  </style>
  <script type="importmap">
    {{
      "imports": {{
        "three": "https://cdn.jsdelivr.net/npm/three@0.169.0/build/three.module.js",
        "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.169.0/examples/jsm/",
        "@pixiv/three-vrm": "https://cdn.jsdelivr.net/npm/@pixiv/three-vrm@3.2.0/lib/three-vrm.module.js"
      }}
    }}
  </script>
</head>
<body class="bg-obsidian text-slate-100 font-sans min-h-screen flex flex-col">

  <header class="w-full border-b border-white/10 bg-panel/90 backdrop-blur-md px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3 sticky top-0 z-30">
    <div class="flex items-center gap-3">
      <div id="brandInitial" class="w-9 h-9 rounded-xl flex items-center justify-center font-bold text-slate-950 text-lg" style="background: linear-gradient(135deg, var(--char-accent), var(--char-secondary));">M</div>
      <div>
        <div class="flex items-center gap-2 flex-wrap">
          <h1 id="brandTitle" class="font-bold text-base sm:text-lg text-white">MARIN // STUDIO</h1>
          <span class="text-[11px] font-mono px-2 py-0.5 rounded-full bg-white/10 border border-white/15">v6.2 • 3D</span>
          <span id="healthBadge" class="text-[11px] font-mono px-2 py-0.5 rounded-full bg-slate-800 text-slate-400 border border-white/10">CHECKING...</span>
        </div>
        <p class="text-xs text-slate-400 hidden sm:block">Model: <span class="font-mono text-slate-200">{PRIMARY_MODEL}</span> • Fallback: <span class="font-mono text-slate-300">{fallback_label}</span></p>
      </div>
    </div>

    <div class="flex items-center gap-2 flex-wrap">
      <select id="charSelect" onchange="switchCharacter(this.value)" class="px-3 py-2 rounded-xl text-xs font-semibold bg-panelLight border border-white/15 text-white cursor-pointer"></select>
      <span id="turnBadge" class="px-2.5 py-2 rounded-xl text-[11px] font-mono bg-obsidian border border-white/10 text-slate-300">Turns: 0</span>
      <button id="vibeBtn" type="button" onclick="toggleVibe()" class="px-3 py-2 rounded-xl text-xs bg-panelLight hover:bg-slate-800 border border-white/10 cursor-pointer">Vibe: Casual</button>
      <button id="ttsBtn" type="button" onclick="toggleTTS()" class="px-3 py-2 rounded-xl text-xs bg-panelLight hover:bg-slate-800 border border-white/10 cursor-pointer">Voice: ON</button>
      <button type="button" onclick="openMemoryModal()" class="px-3 py-2 rounded-xl text-xs bg-panelLight hover:bg-slate-800 border border-white/10 cursor-pointer">Memory</button>
      <button type="button" onclick="openModelsModal()" class="px-3 py-2 rounded-xl text-xs bg-panelLight hover:bg-slate-800 border border-white/10 cursor-pointer">Models</button>
      <span id="quotaBadge" class="px-2.5 py-2 rounded-xl text-[11px] font-mono bg-obsidian border border-white/10 text-emerald-300">Free</span>
      <button type="button" onclick="openUpgradeModal()" class="px-3 py-2 rounded-xl text-xs font-semibold text-slate-950 cursor-pointer" style="background: linear-gradient(135deg, var(--char-accent), var(--char-secondary));">Upgrade</button>
    </div>
  </header>

  <main class="flex-1 max-w-[1600px] w-full mx-auto p-3 sm:p-5 grid grid-cols-1 lg:grid-cols-12 gap-4 sm:gap-6">
    <section class="lg:col-span-5 glass rounded-2xl p-4 sm:p-5 flex flex-col justify-between relative overflow-hidden min-h-[500px] lg:min-h-[calc(100vh-110px)]">
      <div id="ambientGlow" class="absolute inset-0 pointer-events-none opacity-30 transition-all duration-700" style="background: radial-gradient(circle at 50% 42%, var(--char-accent) 0%, transparent 68%);"></div>

      <div class="relative z-10 flex items-center justify-between gap-2 flex-wrap">
        <div class="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-obsidian/80 border border-white/15 text-xs font-mono">
          <span id="stateDot" class="w-2.5 h-2.5 rounded-full" style="background: var(--char-accent);"></span>
          <span id="stateLabel" class="font-semibold text-white uppercase">HAPPY</span>
        </div>
        <div class="flex items-center gap-2">
          <button id="stopAudioBtn" type="button" onclick="stopAllVoice()" class="hidden text-[11px] font-mono px-2.5 py-1 rounded-full bg-rose-500/20 text-rose-300 border border-rose-500/40 cursor-pointer">Stop Audio</button>
          <label class="inline-flex items-center gap-1.5 text-xs text-slate-300 bg-obsidian/70 px-3 py-1.5 rounded-full border border-white/10 cursor-pointer select-none">
            <input id="autoSync" type="checkbox" checked class="cursor-pointer" /> Auto-Sync
          </label>
        </div>
      </div>

      <div class="relative z-10 flex-1 flex flex-col items-center justify-center my-2 select-none gap-2">
        <div id="avatarWrap" class="w-full max-w-[360px] aspect-[4/5] flex items-center justify-center relative rounded-2xl overflow-hidden">
          <canvas id="vrmCanvas" class="w-full h-full"></canvas>
          <img id="spriteImg" alt="Character sprite" onerror="showSvg()" onload="showImg()" class="max-h-full max-w-full object-contain rounded-2xl drop-shadow-[0_18px_32px_rgba(0,0,0,0.65)] hidden" />
          <svg id="fallbackSvg" viewBox="0 0 400 480" class="w-full h-full drop-shadow-[0_18px_32px_rgba(0,0,0,0.65)] animate-idle hidden">
            <defs>
              <linearGradient id="hairG" x1="0%" y1="0%" x2="0%" y2="100%">
                <stop id="hairStop1" offset="0%" stop-color="#ffd166" />
                <stop id="hairStop2" offset="100%" stop-color="#ff5c8a" />
              </linearGradient>
            </defs>
            <path d="M98,150 C60,240 58,350 82,445 L318,445 C342,350 340,240 302,150 Z" fill="url(#hairG)" opacity="0.9" />
            <path d="M136,338 Q200,320 264,338 L286,465 L114,465 Z" fill="#1e2438" stroke="#334155" stroke-width="2" />
            <path d="M118,165 C118,108 282,108 282,165 C282,226 266,266 200,292 C134,266 118,226 118,165 Z" fill="#ffe4d6" />
            <ellipse cx="158" cy="214" rx="12" ry="13" fill="#1e1b2e"/>
            <ellipse cx="242" cy="214" rx="12" ry="13" fill="#1e1b2e"/>
            <path d="M188,262 Q200,277 212,262" fill="none" stroke="#801336" stroke-width="2.5" stroke-linecap="round"/>
            <text id="svgNameBadge" x="200" y="425" text-anchor="middle" fill="#fff" font-family="monospace" font-size="14" opacity="0.85">MODEL #1</text>
          </svg>
        </div>
        <div id="outfitBar" class="flex flex-wrap items-center justify-center gap-1.5"></div>
        <div class="flex items-center gap-2">
          <label class="text-[11px] font-mono px-2.5 py-1 rounded-full bg-obsidian/70 border border-white/15 text-slate-300 hover:text-white cursor-pointer">
            Load .VRM 3D
            <input id="vrmFileInput" type="file" accept=".vrm,.glb" class="hidden" />
          </label>
          <span id="vrmStatus" class="text-[10px] font-mono text-emerald-400">3D VRM primary</span>
        </div>
        <p id="charTagline" class="text-xs text-slate-400 text-center"></p>
      </div>

      <div class="relative z-10 bg-obsidian/80 border border-white/10 rounded-xl p-2.5 space-y-2">
        <div class="flex items-center justify-between px-1">
          <span class="text-[11px] font-mono uppercase text-slate-400">3D Mood Preview (18)</span>
          <span id="spriteFile" class="text-[11px] font-mono text-slate-500">live sync</span>
        </div>
        <div id="moodGrid" class="grid grid-cols-4 sm:grid-cols-6 lg:grid-cols-4 gap-1.5"></div>
      </div>
    </section>

    <section class="lg:col-span-7 glass rounded-2xl flex flex-col overflow-hidden h-[620px] lg:h-[calc(100vh-110px)]">
      <div class="px-4 sm:px-6 py-3.5 border-b border-white/10 flex items-center justify-between bg-panel/60">
        <div class="flex items-center gap-3">
          <div id="chatAvatar" class="w-10 h-10 rounded-full bg-obsidian border-2 flex items-center justify-center font-bold text-sm" style="border-color: var(--char-accent); color: var(--char-accent);">M</div>
          <div>
            <h2 id="chatCharName" class="text-sm font-semibold text-white">Marin Kitagawa</h2>
            <p id="chatSubtitle" class="text-xs text-slate-400">Model #1 • Online</p>
          </div>
        </div>
        <button type="button" onclick="clearChat()" class="text-xs text-slate-400 hover:text-white px-2.5 py-1.5 rounded-lg hover:bg-white/5 cursor-pointer">Clear</button>
      </div>

      <div id="chatMessages" class="flex-1 overflow-y-auto p-4 sm:p-6 space-y-4"></div>
      <div id="quickPrompts" class="px-4 sm:px-6 py-2.5 border-t border-white/5 bg-obsidian/40 flex items-center gap-2 overflow-x-auto"></div>

      <form onsubmit="handleSubmit(event)" class="p-3 sm:p-4 border-t border-white/10 bg-panel/80 flex items-center gap-2 sm:gap-3">
        <input id="userInput" type="text" maxlength="4000" autocomplete="off" placeholder="Message..." class="flex-1 bg-obsidian border border-white/10 focus:border-white/40 focus:outline-none rounded-xl px-4 py-3 text-sm text-white placeholder-slate-500" />
        <button id="sendBtn" type="submit" class="px-5 py-3 rounded-xl text-white font-semibold text-sm cursor-pointer disabled:opacity-55" style="background: var(--char-accent);">Send</button>
      </form>
    </section>
  </main>

  <div id="modelsModal" class="fixed inset-0 z-50 hidden items-center justify-center bg-black/75 backdrop-blur-sm p-4" onclick="if(event.target===this) closeModal('modelsModal')">
    <div class="bg-panel border border-white/15 rounded-2xl max-w-lg w-full p-6 shadow-2xl space-y-4">
      <div class="flex items-center justify-between border-b border-white/10 pb-3">
        <h3 class="text-base font-bold text-white">Registered Character Models</h3>
        <button type="button" onclick="closeModal('modelsModal')" class="text-slate-400 hover:text-white text-lg cursor-pointer">&times;</button>
      </div>
      <div id="modelsList" class="space-y-2 text-xs"></div>
      <div class="flex justify-end"><button type="button" onclick="closeModal('modelsModal')" class="px-4 py-2 rounded-xl text-xs bg-panelLight text-slate-200 cursor-pointer">Close</button></div>
    </div>
  </div>

  <div id="memoryModal" class="fixed inset-0 z-50 hidden items-center justify-center bg-black/75 backdrop-blur-sm p-4" onclick="if(event.target===this) closeModal('memoryModal')">
    <div class="bg-panel border border-white/15 rounded-2xl max-w-md w-full p-6 shadow-2xl space-y-4">
      <div class="flex items-center justify-between border-b border-white/10 pb-3">
        <h3 class="text-base font-bold text-white">Memory Snapshot</h3>
        <button type="button" onclick="closeModal('memoryModal')" class="text-slate-400 hover:text-white text-lg cursor-pointer">&times;</button>
      </div>
      <div id="memoryBody" class="text-xs text-slate-300 space-y-2 max-h-64 overflow-y-auto">Loading...</div>
      <div class="flex justify-end"><button type="button" onclick="closeModal('memoryModal')" class="px-4 py-2 rounded-xl text-xs bg-panelLight text-slate-200 cursor-pointer">Close</button></div>
    </div>
  </div>

  <script>
    const CHARACTERS = {json.dumps(characters, ensure_ascii=False)};
    const SPRITES = {json.dumps(all_sprites, ensure_ascii=False)};
    const OUTFITS = {json.dumps(all_outfits, ensure_ascii=False)};
    const VRM_MODELS = {json.dumps(all_vrms, ensure_ascii=False)};
    const VRM_OUTFITS = {json.dumps(all_vrm_outfits, ensure_ascii=False)};
    const ALL_MOODS = {json.dumps(PREVIEW_MOODS, ensure_ascii=False)};
    const audioEl = new Audio();

    const CHECKOUT_URL = {json.dumps(PRO_CHECKOUT_URL, ensure_ascii=False)};
    const SESSION_ID = (() => {{
      try {{
        let sid = localStorage.getItem('studio_session_id');
        if (!sid) {{
          sid = (crypto.randomUUID ? crypto.randomUUID() : 's_' + Math.random().toString(36).slice(2) + Date.now());
          localStorage.setItem('studio_session_id', sid);
        }}
        return sid;
      }} catch (_) {{
        return 'anon_' + Math.random().toString(36).slice(2);
      }}
    }})();

    const state = {{
      characterId: CHARACTERS[0]?.id || 'model_1',
      outfit: 'auto',
      activeOutfit: 'default',
      vibe: 'anime_casual',
      ttsEnabled: true,
      turns: {{}},
      logs: {{}},
      busy: false,
    }};

    const MOOD_COLORS = {{
      happy:'#ff5c8a', excited:'#fb7185', laughing:'#f43f5e', playful:'#e879f9',
      proud:'#fbbf24', smug:'#c084fc', embarrassed:'#f472b6', blushing:'#fb7185',
      shy:'#f9a8d4', curious:'#2dd4bf', thinking:'#f59e0b', serious:'#38bdf8',
      shocked:'#facc15', sad:'#60a5fa', angry:'#ef4444', annoyed:'#f97316',
      sleepy:'#818cf8', impressed:'#34d399'
    }};

    const activeChar = () => CHARACTERS.find(c => c.id === state.characterId) || CHARACTERS[0];
    const esc = (s) => {{ const d = document.createElement('div'); d.textContent = s ?? ''; return d.innerHTML; }};
    const openModal = (id) => {{ const m = document.getElementById(id); m.classList.remove('hidden'); m.classList.add('flex'); }};
    const closeModal = (id) => {{ const m = document.getElementById(id); m.classList.add('hidden'); m.classList.remove('flex'); }};
    const showSvg = () => {{ document.getElementById('spriteImg').classList.add('hidden'); document.getElementById('fallbackSvg').classList.remove('hidden'); }};
    const showImg = () => {{ document.getElementById('spriteImg').classList.remove('hidden'); document.getElementById('fallbackSvg').classList.add('hidden'); }};

    function applyTheme() {{
      const c = activeChar();
      document.documentElement.style.setProperty('--char-accent', c.accent);
      document.documentElement.style.setProperty('--char-secondary', c.secondary);
      document.getElementById('brandInitial').textContent = c.short_name[0];
      document.getElementById('brandTitle').textContent = `${{c.short_name.toUpperCase()}} // STUDIO`;
      document.getElementById('chatAvatar').textContent = c.short_name[0];
      document.getElementById('chatCharName').textContent = c.name;
      document.getElementById('chatSubtitle').textContent = `Model #${{c.slot}} • ${{c.series}}`;
      document.getElementById('charTagline').textContent = c.tagline;
      document.getElementById('svgNameBadge').textContent = `MODEL #${{c.slot}} • ${{c.short_name.toUpperCase()}}`;
      document.getElementById('hairStop1').setAttribute('stop-color', c.secondary);
      document.getElementById('hairStop2').setAttribute('stop-color', c.accent);
      document.getElementById('userInput').placeholder = (c.id === 'model_2') ? 'Ask Akane about homework, math, or code...' : `Message ${{c.short_name}}... (Enter to send)`;
      document.getElementById('turnBadge').textContent = `Turns: ${{state.turns[c.id] || 0}}`;

      const vrmOutfitMap = VRM_OUTFITS[c.id] || {{}};
      const outfitMap = OUTFITS[c.id] || {{}};
      const bar = document.getElementById('outfitBar');
      const extras = (c.outfits || []).filter(o => o.id !== 'default' && (vrmOutfitMap[o.id] || outfitMap[o.id]));
      if (extras.length > 0) {{
        const pills = [{{ id: 'auto', label: 'Auto 3D' }}, {{ id: 'default', label: 'Default' }}, ...extras];
        bar.innerHTML = pills.map(o => {{
          const selected = state.outfit === o.id;
          const wearing = state.outfit === 'auto' && state.activeOutfit === o.id && o.id !== 'default';
          const is3d = (o.id === 'auto' || o.id === 'default') ? Boolean(VRM_MODELS[c.id]) : Boolean(vrmOutfitMap[o.id]);
          const cls = selected
            ? 'bg-white/15 border-white/40 text-white'
            : wearing
              ? 'bg-white/10 border-white/30 text-white'
              : 'bg-obsidian/70 border-white/10 text-slate-400 hover:text-white';
          const dot = is3d ? '<span class="inline-block w-1.5 h-1.5 rounded-full bg-emerald-400 mr-1"></span>' : '';
          return `<button type="button" onclick="setOutfit('${{o.id}}')" class="px-2.5 py-1 rounded-full text-[11px] font-medium border cursor-pointer ${{cls}}">${{dot}}${{esc(o.label)}}</button>`;
        }}).join('');
      }} else {{
        bar.innerHTML = '';
      }}

      const qp = document.getElementById('quickPrompts');
      qp.innerHTML = `<span class="text-[11px] font-mono text-slate-500 shrink-0">PROMPTS:</span>` +
        c.quick_prompts.map(p => `<button type="button" data-p="${{esc(p.text)}}" class="shrink-0 text-xs px-3 py-1.5 rounded-full bg-panelLight hover:bg-white/10 border border-white/10 text-slate-200 cursor-pointer">${{esc(p.label)}}</button>`).join('');
      qp.querySelectorAll('button').forEach(b => b.onclick = () => !state.busy && sendMessage(b.dataset.p));
    }}

    function resolveVrmForOutfit(charId, oid) {{
      const vrmMap = VRM_OUTFITS[charId] || {{}};
      if (oid && oid !== 'auto' && oid !== 'default' && vrmMap[oid]) return vrmMap[oid];
      return VRM_MODELS[charId] || '';
    }}

    function loadActiveVrm(charId, oid) {{
      const url = resolveVrmForOutfit(charId, oid);
      if (window.loadVrmFromUrl && url) {{
        const label = url.split('/').pop();
        window.loadVrmFromUrl(url, label);
        return true;
      }}
      return false;
    }}

    function setOutfit(oid) {{
      state.outfit = oid;
      if (oid === 'auto' || oid === 'default') {{
        state.activeOutfit = 'default';
        applyTheme();
        loadActiveVrm(state.characterId, 'default');
        setExpression(document.getElementById('stateLabel')?.textContent?.toLowerCase() || 'happy');
      }} else {{
        state.activeOutfit = oid;
        applyTheme();
        const used3d = loadActiveVrm(state.characterId, oid);
        if (!used3d && (OUTFITS[state.characterId] || {{}})[oid]) {{
          setSprite(OUTFITS[state.characterId][oid], oid);
        }}
      }}
    }}

    function setSprite(url, label) {{
      const img = document.getElementById('spriteImg');
      if (url) {{
        if (img.dataset.current !== url) {{ img.dataset.current = url; img.src = url; }}
        else showImg();
        document.getElementById('spriteFile').textContent = url.split('/').pop();
      }} else {{
        showSvg();
        document.getElementById('spriteFile').textContent = label || 'svg avatar';
      }}
      const w = document.getElementById('avatarWrap');
      w.classList.remove('animate-pop'); void w.offsetWidth; w.classList.add('animate-pop');
    }}

    function setExpression(mood, spriteUrl = '') {{
      const m = (mood || 'happy').toLowerCase();
      const color = MOOD_COLORS[m] || activeChar().accent;
      document.getElementById('stateLabel').textContent = m.toUpperCase();
      document.getElementById('stateDot').style.background = color;
      document.getElementById('ambientGlow').style.background = `radial-gradient(circle at 50% 42%, ${{color}} 0%, transparent 68%)`;

      const lockedUrl = (state.outfit !== 'default' && state.outfit !== 'auto') ? (OUTFITS[state.characterId] || {{}})[state.outfit] : '';
      const autoUrl = (state.outfit === 'auto' && state.activeOutfit !== 'default') ? (OUTFITS[state.characterId] || {{}})[state.activeOutfit] : '';
      const cat = SPRITES[state.characterId] || {{}};
      if (window.setVrmMood) window.setVrmMood(m);
      if (document.getElementById('vrmCanvas').classList.contains('hidden')) setSprite(lockedUrl || spriteUrl || autoUrl || cat[m] || cat.happy || '', m);

      document.querySelectorAll('[data-mood]').forEach(b => {{
        const act = b.dataset.mood === m;
        b.className = act
          ? 'py-1.5 px-1.5 rounded-lg text-[11px] font-semibold border border-white/40 bg-white/15 text-white capitalize cursor-pointer'
          : 'py-1.5 px-1.5 rounded-lg text-[11px] border border-white/10 bg-panelLight/70 text-slate-300 hover:bg-panelLight capitalize cursor-pointer';
      }});
    }}

    function switchCharacter(id) {{
      stopAllVoice();
      state.characterId = id;
      state.outfit = 'auto';
      state.activeOutfit = 'default';
      document.getElementById('charSelect').value = id;
      applyTheme();
      if (window.loadVrmFromUrl) window.loadVrmFromUrl(VRM_MODELS[state.characterId] || '', VRM_MODELS[state.characterId] ? `${{state.characterId}}.vrm` : '');
      setExpression('happy');
      renderLog();
    }}

    function renderLog() {{
      const box = document.getElementById('chatMessages');
      const entries = state.logs[state.characterId] || [];
      box.innerHTML = '';
      entries.forEach(m => renderBubble(m.role, m.text, m.mood, m.outfit || ''));
      if (!entries.length) {{
        const c = activeChar();
        renderBubble('assistant', `Model #${{c.slot}} (${{c.name}}) is ready in 3D VRM with 18 moods & voice!`, 'happy');
      }}
    }}

    function renderBubble(role, text, mood = '') {{
      const box = document.getElementById('chatMessages');
      const c = activeChar();
      const isUser = role === 'user';
      const div = document.createElement('div');
      div.className = `flex flex-col ${{isUser ? 'items-end' : 'items-start'}}`;
      const moodBadge = (!isUser && mood) ? `<span class="text-[10px] font-mono uppercase px-2 py-0.5 rounded-full border border-white/15 bg-white/5">[${{esc(mood)}}]</span>` : '';
      const outfitBadge = (!isUser && arguments[3] && arguments[3] !== 'default') ? `<span class="text-[10px] font-mono uppercase px-2 py-0.5 rounded-full border border-white/25 bg-white/10" style="color: var(--char-secondary);">[${{esc(arguments[3])}}]</span>` : '';
      const badge = moodBadge + outfitBadge;
      div.innerHTML = `
        <div class="flex items-center gap-2 mb-1 px-1"><span class="text-[11px] font-medium ${{isUser?'text-slate-400':'text-white'}}">${{isUser?'You':esc(c.short_name)}}</span>${{badge}}</div>
        <div class="max-w-[85%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${{isUser?'text-white rounded-tr-sm':'bg-panelLight border border-white/10 text-slate-100 rounded-tl-sm'}}" style="${{isUser?'background: var(--char-accent);':''}}">${{esc(text).replace(/\\n/g,'<br>')}}</div>`;
      box.appendChild(div);
      box.scrollTop = box.scrollHeight;
    }}

    function stopAllVoice() {{
      audioEl.pause(); audioEl.currentTime = 0;
      if ('speechSynthesis' in window) window.speechSynthesis.cancel();
      document.getElementById('stopAudioBtn').classList.add('hidden');
    }}

    function playVoice(url, text) {{
      if (!state.ttsEnabled) return;
      stopAllVoice();
      if (url) {{
        audioEl.src = `${{url}}${{url.includes('?')?'&':'?'}}t=${{Date.now()}}`;
        audioEl.onplay = () => document.getElementById('stopAudioBtn').classList.remove('hidden');
        audioEl.onended = () => document.getElementById('stopAudioBtn').classList.add('hidden');
        audioEl.play().catch(() => {{}});
      }}
    }}

    function toggleVibe() {{
      state.vibe = state.vibe === 'anime_casual' ? 'anime_focus' : 'anime_casual';
      document.getElementById('vibeBtn').textContent = state.vibe === 'anime_focus' ? 'Vibe: Focus' : 'Vibe: Casual';
    }}

    function toggleTTS() {{
      state.ttsEnabled = !state.ttsEnabled;
      document.getElementById('ttsBtn').textContent = state.ttsEnabled ? 'Voice: ON' : 'Voice: OFF';
      if (!state.ttsEnabled) stopAllVoice();
    }}

    async function sendMessage(text) {{
      if (state.busy || !text) return;
      state.busy = true;
      document.getElementById('sendBtn').disabled = true;
      const list = state.logs[state.characterId] || (state.logs[state.characterId] = []);
      list.push({{ role:'user', text, mood:'' }});
      renderBubble('user', text);
      if (document.getElementById('autoSync').checked) setExpression('thinking');

      try {{
        const res = await fetch('/api/chat', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ message: text, character_id: state.characterId, vibe: state.vibe, voice_enabled: state.ttsEnabled, outfit: state.outfit, session_id: SESSION_ID }}),
        }});
        const d = await res.json().catch(() => ({{}}));
        if (res.status === 429) {{
          openUpgradeModal();
          throw new Error(d.detail || d.error || 'Limit reached');
        }}
        if (!res.ok) throw new Error(d.detail || d.error || `HTTP ${{res.status}}`);
        if (typeof d.remaining_today === 'number') updateQuotaBadge(d.remaining_today);
        const mood = (d.mood || 'happy').toLowerCase();
        const chosenOutfit = (d.outfit_chosen || '').toLowerCase();
        if (state.outfit === 'auto' && chosenOutfit) {{
          state.activeOutfit = chosenOutfit;
          applyTheme();
          if (d.vrm_url && window.loadVrmFromUrl) {{
            window.loadVrmFromUrl(d.vrm_url, d.vrm_url.split('/').pop());
          }} else {{
            loadActiveVrm(state.characterId, chosenOutfit);
          }}
        }} else if (d.vrm_url && window.loadVrmFromUrl && state.outfit !== 'auto') {{
          window.loadVrmFromUrl(d.vrm_url, d.vrm_url.split('/').pop());
        }}
        const badgeOutfit = (state.outfit === 'auto' && chosenOutfit && chosenOutfit !== 'default') ? chosenOutfit : '';
        list.push({{ role:'assistant', text: d.reply, mood, outfit: badgeOutfit }});
        state.turns[state.characterId] = (state.turns[state.characterId] || 0) + 1;
        document.getElementById('turnBadge').textContent = `Turns: ${{state.turns[state.characterId]}}`;
        if (document.getElementById('autoSync').checked) setExpression(mood, d.sprite_url || '');
        renderBubble('assistant', d.reply, mood, badgeOutfit);
        playVoice(d.audio_url || '', d.reply);
      }} catch (err) {{
        renderBubble('assistant', `Request failed (${{err.message}}).`, 'serious');
      }} finally {{
        state.busy = false;
        document.getElementById('sendBtn').disabled = false;
      }}
    }}

    function handleSubmit(e) {{
      e.preventDefault();
      const el = document.getElementById('userInput');
      const t = el.value.trim();
      if (!t) return;
      el.value = '';
      sendMessage(t);
    }}

    async function clearChat() {{
      if (state.busy) return;
      stopAllVoice();
      await fetch('/api/reset', {{ method:'POST', headers:{{'Content-Type':'application/json'}}, body: JSON.stringify({{ character_id: state.characterId, session_id: SESSION_ID }}) }}).catch(() => {{}});
      state.turns[state.characterId] = 0;
      state.logs[state.characterId] = [];
      document.getElementById('turnBadge').textContent = 'Turns: 0';
      renderLog();
      setExpression('happy');
    }}

    function openModelsModal() {{
      document.getElementById('modelsList').innerHTML = CHARACTERS.map(c => {{
        const sc = Object.keys(SPRITES[c.id] || {{}}).length;
        const oc = Object.keys(OUTFITS[c.id] || {{}}).length;
        return `<div class="flex items-center justify-between p-3 rounded-xl bg-obsidian/70 border border-white/10">
          <div>
            <div class="font-semibold text-white">#${{c.slot}} ${{esc(c.name)}}</div>
            <div class="text-slate-400">${{sc}} mood mappings • ${{oc}} outfits • Voice: ${{c.voice_configured ? 'Ready' : 'Not set'}}</div>
          </div>
          <button type="button" onclick="switchCharacter('${{c.id}}'); closeModal('modelsModal');" class="px-3 py-1.5 rounded-lg text-white cursor-pointer" style="background:${{c.accent}};">Select</button>
        </div>`;
      }}).join('');
      openModal('modelsModal');
    }}

    async function openMemoryModal() {{
      openModal('memoryModal');
      const d = await (await fetch('/api/memory')).json();
      document.getElementById('memoryBody').innerHTML = d.facts.length
        ? `<p class="text-slate-400 mb-2">Recent turns: ${{d.recent_turns_count}}</p>` + d.facts.map(f => `<div class="bg-obsidian/70 rounded-lg px-3 py-2">${{esc(f)}}</div>`).join('')
        : `<p class="text-slate-400">No saved facts yet. Recent turns: ${{d.recent_turns_count}}.</p>`;
    }}

    async function checkHealth() {{
      const b = document.getElementById('healthBadge');
      try {{
        const d = await (await fetch('/api/health')).json();
        b.textContent = d.api_key_configured ? 'API READY' : 'NO GEMINI KEY';
        b.className = d.api_key_configured
          ? 'text-[11px] font-mono px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
          : 'text-[11px] font-mono px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-300 border border-amber-500/30';
      }} catch (_) {{ b.textContent = 'OFFLINE'; }}
    }}

    function updateQuotaBadge(rem) {{
      const el = document.getElementById('quotaBadge');
      if (!el) return;
      el.textContent = rem >= 999 ? 'Pro: ∞' : `Left: ${{rem}}`;
      el.className = rem <= 3 && rem < 999
        ? 'px-2.5 py-2 rounded-xl text-[11px] font-mono bg-rose-500/15 border border-rose-500/40 text-rose-300'
        : 'px-2.5 py-2 rounded-xl text-[11px] font-mono bg-obsidian border border-white/10 text-emerald-300';
    }}

    function openUpgradeModal() {{
      const slot = document.getElementById('checkoutSlot');
      if (CHECKOUT_URL) {{
        slot.innerHTML = `<a href="${{esc(CHECKOUT_URL)}}" target="_blank" rel="noopener noreferrer" class="block text-center w-full py-2 rounded-xl font-semibold text-slate-950" style="background: linear-gradient(135deg, var(--char-accent), var(--char-secondary));">Open Checkout / Support</a>`;
      }} else {{
        slot.innerHTML = `<div class="text-[11px] text-amber-300 bg-amber-500/10 border border-amber-500/30 rounded-lg px-2.5 py-1.5">Billing link not set yet — add PRO_CHECKOUT_URL in .env when ready.</div>`;
      }}
      openModal('upgradeModal');
    }}

    async function redeemUnlockCode() {{
      const inp = document.getElementById('unlockCodeInput');
      const st = document.getElementById('unlockStatus');
      const code = (inp.value || '').trim();
      if (!code) return;
      const res = await fetch('/api/unlock', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ code, session_id: SESSION_ID }}),
      }});
      const d = await res.json().catch(() => ({{}}));
      if (res.ok && d.ok) {{
        st.textContent = 'Unlocked! Enjoy unlimited daily messages.';
        st.className = 'text-[11px] text-emerald-300';
        updateQuotaBadge(9999);
        inp.value = '';
      }} else {{
        st.textContent = d.detail || 'Invalid access code.';
        st.className = 'text-[11px] text-rose-300';
      }}
    }}

    window.addEventListener('DOMContentLoaded', () => {{
      const sel = document.getElementById('charSelect');
      sel.innerHTML = CHARACTERS.map(c => `<option value="${{c.id}}">#${{c.slot}} ${{esc(c.name)}}</option>`).join('');
      document.getElementById('moodGrid').innerHTML = ALL_MOODS.map(m => `<button type="button" data-mood="${{m}}" onclick="setExpression('${{m}}')" class="py-1.5 px-1.5 rounded-lg text-[11px] border border-white/10 bg-panelLight/70 text-slate-300 capitalize cursor-pointer">${{m}}</button>`).join('');
      applyTheme();
      setExpression('happy');
      renderLog();
      checkHealth();
    }});
  </script>
  <script type="module">
    import * as THREE from 'three';
    import {{ GLTFLoader }} from 'three/addons/loaders/GLTFLoader.js';
    import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
    import {{ VRMLoaderPlugin, VRMUtils }} from '@pixiv/three-vrm';

    let renderer, scene, camera, controls, currentVrm = null, clock = new THREE.Clock();
    let audioCtx = null, audioAnalyser = null, audioData = null;
    let resizeObs = null;
    const connectedAudioEls = new WeakSet();

    function getStageSize(canvas) {{
      const parent = canvas.parentElement;
      const w = Math.max(240, (parent && parent.clientWidth) || canvas.clientWidth || 360);
      const h = Math.max(300, (parent && parent.clientHeight) || canvas.clientHeight || 460);
      return {{ w, h }};
    }}

    function resizeRenderer() {{
      const canvas = document.getElementById('vrmCanvas');
      if (!canvas || !renderer || !camera) return;
      const {{ w, h }} = getStageSize(canvas);
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }}

    function initScene() {{
      const canvas = document.getElementById('vrmCanvas');
      if (!canvas || renderer) return;
      const {{ w, h }} = getStageSize(canvas);
      renderer = new THREE.WebGLRenderer({{ canvas, alpha: true, antialias: true, powerPreference: 'high-performance' }});
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.setSize(w, h, false);

      scene = new THREE.Scene();
      camera = new THREE.PerspectiveCamera(28, w / h, 0.05, 30);
      camera.position.set(0, 1.38, 1.65);

      const key = new THREE.DirectionalLight(0xfff5f8, 1.35);
      key.position.set(1.2, 2.2, 2.4);
      const rim = new THREE.DirectionalLight(0x9bd7ff, 0.65);
      rim.position.set(-1.5, 1.8, -1.8);
      const hemi = new THREE.HemisphereLight(0xffffff, 0x3b3f5c, 0.9);
      scene.add(key, rim, hemi);

      controls = new OrbitControls(camera, canvas);
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;
      controls.enablePan = false;
      controls.minDistance = 0.65;
      controls.maxDistance = 4.2;
      controls.target.set(0, 1.25, 0);
      controls.update();

      if (typeof ResizeObserver !== 'undefined' && canvas.parentElement) {{
        resizeObs = new ResizeObserver(() => resizeRenderer());
        resizeObs.observe(canvas.parentElement);
      }}
      window.addEventListener('resize', resizeRenderer);
      animate();
    }}

    function applyRelaxedPose(vrm) {{
      if (!vrm || !vrm.humanoid) return;
      try {{
        const getBone = (name) => vrm.humanoid.getNormalizedBoneNode(name);
        const lUpper = getBone('leftUpperArm');
        const rUpper = getBone('rightUpperArm');
        const lLower = getBone('leftLowerArm');
        const rLower = getBone('rightLowerArm');
        const spine = getBone('spine');
        if (lUpper) lUpper.rotation.z = -1.18;
        if (rUpper) rUpper.rotation.z = 1.18;
        if (lLower) lLower.rotation.y = 0.25;
        if (rLower) rLower.rotation.y = -0.25;
        if (spine) spine.rotation.x = 0.03;
      }} catch (_) {{}}
    }}

    function frameCameraToVrm(vrm) {{
      if (!camera || !controls || !vrm) return;
      try {{
        const head = vrm.humanoid?.getNormalizedBoneNode('head');
        const pos = new THREE.Vector3();
        if (head) {{
          head.getWorldPosition(pos);
          const targetY = Math.max(0.9, pos.y - 0.08);
          controls.target.set(0, targetY, 0);
          camera.position.set(0, pos.y + 0.04, 1.48);
        }} else {{
          const box = new THREE.Box3().setFromObject(vrm.scene);
          const size = box.getSize(new THREE.Vector3());
          const center = box.getCenter(new THREE.Vector3());
          controls.target.set(0, center.y + size.y * 0.18, 0);
          camera.position.set(0, center.y + size.y * 0.24, Math.max(1.2, size.y * 1.15));
        }}
        controls.update();
      }} catch (_) {{}}
    }}

    function setExpr(em, name, val) {{
      if (!em || typeof em.setValue !== 'function') return;
      try {{ em.setValue(name, val); }} catch (_) {{}}
    }}

    const ALL_EXPR_KEYS = ['happy','angry','sad','surprised','relaxed','neutral','blinkLeft','blinkRight','lookDown','lookUp','lookLeft','lookRight','ee','ih','oh','ou'];
    const VRM_MOOD_PRESETS = {{
      happy:       {{ expr: {{ happy: 0.9 }},                       head: {{ x: -0.02, y:  0.00, z:  0.04 }} }},
      excited:     {{ expr: {{ happy: 1.0, oh: 0.35 }},             head: {{ x: -0.06, y:  0.00, z:  0.05 }} }},
      laughing:    {{ expr: {{ happy: 1.0, blinkLeft: 0.85, blinkRight: 0.85, ee: 0.45 }}, head: {{ x: -0.05, y: 0.00, z: 0.06 }} }},
      playful:     {{ expr: {{ happy: 0.75, blinkLeft: 0.95 }},     head: {{ x: -0.02, y:  0.06, z:  0.10 }} }},
      proud:       {{ expr: {{ happy: 0.85, relaxed: 0.3 }},        head: {{ x: -0.08, y:  0.00, z:  0.00 }} }},
      smug:        {{ expr: {{ relaxed: 0.7, happy: 0.35 }},        head: {{ x: -0.05, y:  0.10, z: -0.06 }} }},
      embarrassed: {{ expr: {{ relaxed: 0.55, lookDown: 0.4, happy: 0.25 }}, head: {{ x: 0.08, y: -0.08, z: -0.06 }} }},
      blushing:    {{ expr: {{ happy: 0.45, relaxed: 0.5, lookLeft: 0.35 }}, head: {{ x: 0.06, y: 0.10, z: 0.07 }} }},
      shy:         {{ expr: {{ sad: 0.25, relaxed: 0.45, lookDown: 0.5 }},   head: {{ x: 0.12, y: -0.10, z: 0.05 }} }},
      curious:     {{ expr: {{ surprised: 0.3, neutral: 0.4, lookUp: 0.2 }}, head: {{ x: -0.03, y: 0.04, z: 0.14 }} }},
      thinking:    {{ expr: {{ neutral: 0.6, lookUp: 0.45, lookRight: 0.25 }}, head: {{ x: -0.04, y: -0.07, z: 0.09 }} }},
      serious:     {{ expr: {{ neutral: 0.8, angry: 0.22 }},        head: {{ x:  0.04, y:  0.00, z:  0.00 }} }},
      shocked:     {{ expr: {{ surprised: 1.0, oh: 0.65 }},         head: {{ x: -0.08, y:  0.00, z: -0.02 }} }},
      sad:         {{ expr: {{ sad: 0.9, lookDown: 0.35 }},         head: {{ x:  0.12, y:  0.00, z: -0.04 }} }},
      angry:       {{ expr: {{ angry: 0.95 }},                      head: {{ x:  0.06, y:  0.00, z:  0.00 }} }},
      annoyed:     {{ expr: {{ angry: 0.55, lookLeft: 0.3 }},       head: {{ x:  0.03, y: -0.09, z: -0.05 }} }},
      sleepy:      {{ expr: {{ relaxed: 0.75, blinkLeft: 0.55, blinkRight: 0.55, lookDown: 0.25 }}, head: {{ x: 0.10, y: 0.02, z: 0.11 }} }},
      impressed:   {{ expr: {{ surprised: 0.45, happy: 0.65 }},     head: {{ x: -0.06, y:  0.00, z:  0.04 }} }},
    }};

    let currentMoodName = 'happy';
    let currentMoodExpr = {{}};
    let targetMoodExpr = {{ ...VRM_MOOD_PRESETS.happy.expr }};
    let targetHeadRot = {{ ...VRM_MOOD_PRESETS.happy.head }};
    let currentLoadedVrmUrl = '';

    window.setVrmMood = (mood) => {{
      const key = (mood || 'happy').toLowerCase();
      currentMoodName = key;
      const preset = VRM_MOOD_PRESETS[key] || VRM_MOOD_PRESETS.happy;
      targetMoodExpr = {{ ...preset.expr }};
      targetHeadRot = {{ ...preset.head }};
      const fileEl = document.getElementById('spriteFile');
      if (fileEl && currentVrm) fileEl.textContent = `3D: ${{key}}`;
    }};

    window.attachVrmAudio = (audioEl) => {{
      if (!audioEl || connectedAudioEls.has(audioEl)) return;
      try {{
        const Ctx = window.AudioContext || window.webkitAudioContext;
        if (!Ctx) return;
        audioCtx = audioCtx || new Ctx();
        if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {{}});
        const src = audioCtx.createMediaElementSource(audioEl);
        audioAnalyser = audioCtx.createAnalyser();
        audioAnalyser.fftSize = 256;
        audioData = new Uint8Array(audioAnalyser.frequencyBinCount);
        src.connect(audioAnalyser);
        audioAnalyser.connect(audioCtx.destination);
        connectedAudioEls.add(audioEl);
      }} catch (_) {{}}
    }};

    window.loadVrmFromUrl = (url, label = '') => {{
      const canvas = document.getElementById('vrmCanvas');
      const status = document.getElementById('vrmStatus');
      if (!url) {{
        currentLoadedVrmUrl = '';
        canvas?.classList.add('hidden');
        document.getElementById('spriteImg')?.classList.remove('hidden');
        if (status) status.textContent = '2D fallback';
        return;
      }}
      if (currentVrm && currentLoadedVrmUrl === url) {{
        canvas?.classList.remove('hidden');
        document.getElementById('spriteImg')?.classList.add('hidden');
        document.getElementById('fallbackSvg')?.classList.add('hidden');
        return;
      }}
      canvas?.classList.remove('hidden');
      initScene();
      resizeRenderer();
      const loader = new GLTFLoader();
      loader.register((parser) => new VRMLoaderPlugin(parser));
      if (status) status.textContent = 'Loading 3D...';
      loader.load(
        url,
        (gltf) => {{
          const vrm = gltf.userData.vrm;
          if (!vrm) {{
            if (status) status.textContent = 'Invalid VRM file';
            return;
          }}
          if (currentVrm) {{
            scene.remove(currentVrm.scene);
            VRMUtils.deepDispose(currentVrm.scene);
          }}
          try {{ VRMUtils.removeUnnecessaryVertices(gltf.scene); }} catch (_) {{}}
          try {{ VRMUtils.combineSkeletons(gltf.scene); }} catch (_) {{}}
          // Automatically rotate VRM 0.x to face camera without turning VRM 1.0 backwards!
          try {{ VRMUtils.rotateVRM0(vrm); }} catch (_) {{}}
          currentVrm = vrm;
          currentLoadedVrmUrl = url;
          currentMoodExpr = {{}};
          scene.add(currentVrm.scene);
          applyRelaxedPose(currentVrm);
          currentVrm.scene.updateMatrixWorld(true);
          frameCameraToVrm(currentVrm);
          canvas?.classList.remove('hidden');
          document.getElementById('spriteImg')?.classList.add('hidden');
          document.getElementById('fallbackSvg')?.classList.add('hidden');
          if (status) status.textContent = label || '3D VRM live (drag to rotate)';
          window.setVrmMood(document.getElementById('stateLabel')?.textContent || 'happy');
        }},
        (prog) => {{
          if (status && prog && prog.total > 0) {{
            const pct = Math.min(99, Math.round((prog.loaded / prog.total) * 100));
            status.textContent = `Loading 3D (${{pct}}%)...`;
          }}
        }},
        (err) => {{
          console.error('VRM load error:', err);
          if (status) status.textContent = '3D load failed (check console)';
          canvas?.classList.add('hidden');
          document.getElementById('spriteImg')?.classList.remove('hidden');
        }}
      );
    }};

    function animate() {{
      requestAnimationFrame(animate);
      const dt = Math.min(clock.getDelta(), 0.05);
      const t = clock.elapsedTime;
      if (controls) controls.update();
      if (currentVrm) {{
        if (currentVrm.expressionManager) {{
          const em = currentVrm.expressionManager;
          const lerpRate = Math.min(1, dt * 6.0);
          for (const k of ALL_EXPR_KEYS) {{
            const tgt = targetMoodExpr[k] || 0;
            const cur = currentMoodExpr[k] || 0;
            const nxt = cur + (tgt - cur) * lerpRate;
            currentMoodExpr[k] = nxt;
            setExpr(em, k, nxt);
          }}
          // Natural blink only when preset isn't already closing eyes (laughing/playful/sleepy)
          const hasEyePose = (targetMoodExpr.blinkLeft || 0) > 0.2 || (targetMoodExpr.blinkRight || 0) > 0.2;
          const blink = (!hasEyePose && (t % 4.4) > 4.26) ? 1 : 0;
          setExpr(em, 'blink', blink);
          let mouth = 0;
          if (audioAnalyser && audioData) {{
            audioAnalyser.getByteFrequencyData(audioData);
            const avg = audioData.reduce((a, b) => a + b, 0) / audioData.length;
            mouth = Math.min(1, avg / 75);
          }}
          setExpr(em, 'aa', mouth);
        }}
        const headBone = currentVrm.humanoid?.getNormalizedBoneNode?.('head');
        if (headBone) {{
          const pLerp = Math.min(1, dt * 4.0);
          headBone.rotation.x += ((targetHeadRot.x + Math.sin(t * 0.9) * 0.015) - headBone.rotation.x) * pLerp;
          headBone.rotation.y += ((targetHeadRot.y + Math.sin(t * 0.6) * 0.020) - headBone.rotation.y) * pLerp;
          headBone.rotation.z += ((targetHeadRot.z + Math.sin(t * 0.7) * 0.012) - headBone.rotation.z) * pLerp;
        }}
        if (currentVrm.scene) {{
          currentVrm.scene.position.y = Math.sin(t * 1.45) * 0.006;
        }}
        currentVrm.update(dt);
      }}
      if (renderer && scene && camera) renderer.render(scene, camera);
    }}

    document.getElementById('vrmFileInput')?.addEventListener('change', (e) => {{
      const f = e.target.files?.[0];
      if (!f) return;
      const objUrl = URL.createObjectURL(f);
      window.loadVrmFromUrl(objUrl, f.name);
    }});
  </script>
</body>
</html>"""


async def _verify_gumroad_license(license_key: str) -> tuple[bool, str]:
    """Verify a unique Gumroad license key without revealing internal details."""
    if not (GUMROAD_PRODUCT_ID or GUMROAD_PRODUCT_PERMALINK):
        return False, "Gumroad license verification is not configured yet."
    payload: dict[str, str] = {
        "license_key": license_key.strip(),
        "increment_uses_count": "false",
    }
    if GUMROAD_PRODUCT_ID:
        payload["product_id"] = GUMROAD_PRODUCT_ID
    else:
        payload["product_permalink"] = GUMROAD_PRODUCT_PERMALINK
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post("https://api.gumroad.com/v2/licenses/verify", data=payload)
        if resp.status_code != 200:
            return False, "Invalid license key."
        data = resp.json()
        if not data.get("success"):
            return False, "Invalid license key."
        purchase = data.get("purchase") or {}
        if purchase.get("refunded") or purchase.get("chargebacked"):
            return False, "This license key has been refunded or revoked."
        if purchase.get("subscription_cancelled_at") or purchase.get("subscription_failed_at"):
            return False, "This subscription is no longer active."
        return True, "ok"
    except Exception:
        return False, "Could not reach license server. Please try again."


@app.get("/api/health")
def health_check():
    gumroad_ready = bool(GUMROAD_PRODUCT_ID or GUMROAD_PRODUCT_PERMALINK)
    return {
        "ok": True,
        "version": app.version,
        "public_mode": PUBLIC_MODE,
        "free_daily_messages": FREE_DAILY_MESSAGES,
        "rate_limit_per_min": RATE_LIMIT_PER_MIN,
        "billing_configured": bool(PRO_CHECKOUT_URL or PRO_ACCESS_CODE or gumroad_ready),
        "gumroad_configured": gumroad_ready,
        "friend_code_configured": bool(PRO_ACCESS_CODE),
        "primary_model": PRIMARY_MODEL,
        "fallback_models": FALLBACK_MODELS,
        "api_key_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "characters": [c["id"] for c in list_characters()],
    }


@app.post("/api/unlock")
async def unlock_pro(req: UnlockRequest):
    code = req.code.strip()
    if not code:
        raise HTTPException(status_code=400, detail="Please enter a license key or friend code.")
    sid = (req.session_id or "default").strip()[:100]

    # 1) Keep private friend code working alongside unique Gumroad license keys
    if PRO_ACCESS_CODE and hmac.compare_digest(code, PRO_ACCESS_CODE):
        _unlocked_sessions.add(sid)
        return {"ok": True, "tier": "friend", "remaining_today": 9999}

    # 2) Verify unique Gumroad license keys for paying customers
    if GUMROAD_PRODUCT_ID or GUMROAD_PRODUCT_PERMALINK:
        valid, msg = await _verify_gumroad_license(code)
        if valid:
            _unlocked_sessions.add(sid)
            return {"ok": True, "tier": "pro", "remaining_today": 9999}
        raise HTTPException(status_code=403, detail=msg)

    if not PRO_ACCESS_CODE:
        raise HTTPException(status_code=503, detail="Supporter access codes are not configured yet.")
    raise HTTPException(status_code=403, detail="Invalid code or license key.")


@app.get("/api/characters")
def characters_endpoint():
    chars = list_characters()
    for c in chars:
        c["sprites"] = _build_sprite_catalog(c["id"])
        c["outfit_sprites"] = _build_outfit_catalog(c["id"])
        c["vrm_url"] = _model_to_url(c["id"])
        c["vrm_outfits"] = _build_vrm_outfit_catalog(c["id"])
    return {"characters": chars}


@app.get("/api/memory")
def memory_snapshot():
    return _read_memory_stats()


@app.get("/api/tts.mp3")
def get_tts_audio():
    if not DEFAULT_WEB_AUDIO_PATH.exists():
        return JSONResponse({"error": "No audio generated yet"}, status_code=404)
    return FileResponse(path=str(DEFAULT_WEB_AUDIO_PATH), media_type="audio/mpeg", filename="reply.mp3")


@app.post("/api/reset")
async def reset_chat(req: ResetRequest | None = None):
    sid = (req.session_id if req else "default").strip()[:100]
    async with _chat_lock:
        user_map = chat_histories.get(sid)
        if user_map:
            if req and req.character_id:
                user_map.pop(get_character_profile(req.character_id)["id"], None)
            else:
                chat_histories.pop(sid, None)
    if not PUBLIC_MODE:
        _get_memory(refresh=True)
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(_render_studio_html())


async def _run_chat(req: ChatRequest, request: Request) -> JSONResponse:
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    sid = (req.session_id or "default").strip()[:100]
    ckey = _client_key(request, sid)
    allowed, remaining, err_msg = _check_and_bump_quota(ckey, sid)
    if not allowed:
        return JSONResponse({"detail": err_msg, "error": err_msg, "remaining_today": 0}, status_code=429)

    profile = get_character_profile(req.character_id)
    try:
        client = await _get_genai_client()
    except Exception as exc:
        return JSONResponse({"error": f"Gemini client init failed: {exc}"}, status_code=503)

    async with _chat_lock:
        memory_summary = "" if PUBLIC_MODE else _get_memory(refresh=False)
        session_map = chat_histories.setdefault(sid, {})
        history = session_map.setdefault(profile["id"], [])
        mood, chosen_outfit, reply_text, sprite_path = await asyncio.to_thread(
            send_message_with_outfit,
            client=client,
            user_message=message,
            history=history,
            vibe=req.vibe,
            memory_summary=memory_summary,
            character_id=profile["id"],
            memory_path=DEFAULT_MEMORY_PATH,
            voice_enabled=False,
            outfit=req.outfit,
        )
        if not PUBLIC_MODE:
            _get_memory(refresh=True)

    req_outfit = (req.outfit or "auto").strip().lower()
    if req_outfit in {"auto", ""}:
        active_outfit = chosen_outfit or "default"
        outfit_path = resolve_outfit(chosen_outfit, character_id=profile["id"]) if chosen_outfit else None
    else:
        active_outfit = req_outfit
        outfit_path = resolve_outfit(req_outfit, character_id=profile["id"])

    if req_outfit in {"auto", ""} and chosen_outfit == "default":
        final_sprite = resolve_sprite(mood, character_id=profile["id"])
    else:
        final_sprite = outfit_path or sprite_path or resolve_sprite(mood, character_id=profile["id"])
    sprite_url = _sprite_to_url(final_sprite)

    audio_url = ""
    if req.voice_enabled and reply_text:
        ready = await synthesize_to_file(
            text=reply_text,
            mood=mood,
            output_path=DEFAULT_WEB_AUDIO_PATH,
            character_id=profile["id"],
        )
        if ready:
            audio_url = "/api/tts.mp3"

    vrm_url = _model_to_url(profile["id"], outfit_id=active_outfit)
    return JSONResponse({
        "character_id": profile["id"],
        "mood": mood,
        "expression": mood,
        "outfit": active_outfit,
        "outfit_mode": req_outfit,
        "outfit_chosen": chosen_outfit,
        "reply": reply_text,
        "vrm_url": vrm_url,
        "sprite_url": sprite_url,
        "audio_url": audio_url,
        "remaining_today": remaining,
    })


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest, request: Request):
    return await _run_chat(req, request)


@app.post("/chat")
async def chat_legacy_endpoint(req: ChatRequest, request: Request):
    return await _run_chat(req, request)