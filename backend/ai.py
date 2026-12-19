"""Multilingual language lock, 10-class emotion classification, and Google Gemini Free API counselling."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import json
import os
from pathlib import Path
import re
from typing import Any

from dotenv import dotenv_values, load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
import httpx

BACKEND_DIR = Path(__file__).resolve().parent
ENV_FILE_PATH = BACKEND_DIR / ".env"


def load_backend_env(env_path: Path | None = None) -> Path | None:
    """Securely load environment variables from MindCare/backend/.env regardless of CWD."""
    candidates = [env_path] if env_path is not None else [ENV_FILE_PATH, BACKEND_DIR.parent / ".env"]
    for candidate in candidates:
        if candidate is None or not candidate.exists():
            continue
        load_dotenv(dotenv_path=candidate, override=False)
        # Handle UTF-8 with or without Windows BOM cleanly
        raw_text = candidate.read_text(encoding="utf-8-sig")
        parsed: dict[str, str | None] = {}
        for line in raw_text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, val = stripped.split("=", 1)
            parsed[key.strip()] = val.strip()
        # Fallback merge with dotenv_values if needed
        if not parsed:
            parsed = dict(dotenv_values(candidate, encoding="utf-8-sig"))
        for k, v in parsed.items():
            if v is None:
                continue
            if not os.getenv(k, "").strip():
                os.environ[k] = v
        return candidate
    return None


load_backend_env()

# Section 9: 10 non-clinical emotion categories (kept completely separate from language lock).
ALLOWED_EMOTIONS: tuple[str, ...] = (
    "Neutral",
    "Happy",
    "Sad",
    "Stress",
    "Anxiety",
    "Anger",
    "Fear",
    "Loneliness",
    "Hopelessness",
    "Crisis concern",
)

LANGUAGE_CATALOG: tuple[dict[str, str], ...] = (
    {"code": "English", "label": "English", "script": "Latin"},
    {"code": "Tanglish", "label": "Tanglish (Tamil in English)", "script": "Latin (Transliterated Tamil)"},
    {"code": "Tamil", "label": "Tamil (தமிழ்)", "script": "Tamil Script"},
    {"code": "Hindi", "label": "Hindi (हिन्दी)", "script": "Devanagari"},
    {"code": "Romanized Hindi", "label": "Romanized Hindi (Hinglish)", "script": "Latin (Transliterated Hindi)"},
    {"code": "Telugu", "label": "Telugu (తెలుగు)", "script": "Telugu Script"},
    {"code": "Romanized Telugu", "label": "Romanized Telugu", "script": "Latin (Transliterated Telugu)"},
    {"code": "Malayalam", "label": "Malayalam (മലയാളം)", "script": "Malayalam Script"},
    {"code": "Romanized Malayalam", "label": "Romanized Malayalam", "script": "Latin (Transliterated Malayalam)"},
    {"code": "Kannada", "label": "Kannada (ಕನ್ನಡ)", "script": "Kannada Script"},
    {"code": "Romanized Kannada", "label": "Romanized Kannada", "script": "Latin (Transliterated Kannada)"},
    {"code": "Bengali", "label": "Bengali (বাংলা)", "script": "Bengali Script"},
    {"code": "Romanized Bengali", "label": "Romanized Bengali", "script": "Latin (Transliterated Bengali)"},
    {"code": "Marathi", "label": "Marathi (मराठी)", "script": "Devanagari"},
    {"code": "Romanized Marathi", "label": "Romanized Marathi", "script": "Latin (Transliterated Marathi)"},
    {"code": "Gujarati", "label": "Gujarati (ગુજરાતી)", "script": "Gujarati Script"},
    {"code": "Punjabi", "label": "Punjabi (ਪੰਜਾਬੀ)", "script": "Gurmukhi Script"},
    {"code": "Urdu", "label": "Urdu (اردو)", "script": "Arabic-Urdu Script"},
    {"code": "Odia", "label": "Odia (ଓଡ଼ିଆ)", "script": "Odia Script"},
    {"code": "Assamese", "label": "Assamese (অসমীয়া)", "script": "Bengali-Assamese Script"},
    {"code": "Nepali", "label": "Nepali (नेपाली)", "script": "Devanagari"},
    {"code": "Spanish", "label": "Spanish (Español)", "script": "Latin"},
    {"code": "French", "label": "French (Français)", "script": "Latin"},
    {"code": "German", "label": "German (Deutsch)", "script": "Latin"},
    {"code": "Portuguese", "label": "Portuguese (Português)", "script": "Latin"},
    {"code": "Italian", "label": "Italian (Italiano)", "script": "Latin"},
    {"code": "Dutch", "label": "Dutch (Nederlands)", "script": "Latin"},
    {"code": "Russian", "label": "Russian (Русский)", "script": "Cyrillic Script"},
    {"code": "Ukrainian", "label": "Ukrainian (Українська)", "script": "Cyrillic Script"},
    {"code": "Arabic", "label": "Arabic (العربية)", "script": "Arabic Script"},
    {"code": "Persian", "label": "Persian (فارسی)", "script": "Persian Script"},
    {"code": "Hebrew", "label": "Hebrew (עברית)", "script": "Hebrew Script"},
    {"code": "Greek", "label": "Greek (Ελληνικά)", "script": "Greek Script"},
    {"code": "Chinese (Simplified)", "label": "Chinese Simplified (简体中文)", "script": "Simplified Chinese"},
    {"code": "Chinese (Traditional)", "label": "Chinese Traditional (繁體中文)", "script": "Traditional Chinese"},
    {"code": "Japanese", "label": "Japanese (日本語)", "script": "Japanese Kana/Kanji"},
    {"code": "Korean", "label": "Korean (한국어)", "script": "Hangul"},
    {"code": "Thai", "label": "Thai (ไทย)", "script": "Thai Script"},
    {"code": "Vietnamese", "label": "Vietnamese (Tiếng Việt)", "script": "Latin"},
    {"code": "Indonesian", "label": "Indonesian (Bahasa Indonesia)", "script": "Latin"},
    {"code": "Malay", "label": "Malay (Bahasa Melayu)", "script": "Latin"},
    {"code": "Filipino", "label": "Filipino / Tagalog", "script": "Latin"},
    {"code": "Turkish", "label": "Turkish (Türkçe)", "script": "Latin"},
    {"code": "Polish", "label": "Polish (Polski)", "script": "Latin"},
    {"code": "Swahili", "label": "Swahili (Kiswahili)", "script": "Latin"},
    {"code": "Sinhala", "label": "Sinhala (සිංහල)", "script": "Sinhala Script"},
    {"code": "Burmese", "label": "Burmese (မြန်မာ)", "script": "Burmese Script"},
    {"code": "Khmer", "label": "Khmer (ខ្មែរ)", "script": "Khmer Script"},
    {"code": "Lao", "label": "Lao (ລາວ)", "script": "Lao Script"},
)

_SCRIPT_BY_LANGUAGE: dict[str, str] = {item["code"]: item["script"] for item in LANGUAGE_CATALOG}

_EMOTION_ALIASES: dict[str, str] = {
    "neutral": "Neutral",
    "happy": "Happy",
    "happiness": "Happy",
    "joy": "Happy",
    "sad": "Sad",
    "sadness": "Sad",
    "stress": "Stress",
    "stressed": "Stress",
    "stresed": "Stress",
    "anxiety": "Anxiety",
    "anxious": "Anxiety",
    "anxous": "Anxiety",
    "anger": "Anger",
    "angry": "Anger",
    "fear": "Fear",
    "afraid": "Fear",
    "scared": "Fear",
    "loneliness": "Loneliness",
    "lonely": "Loneliness",
    "lonley": "Loneliness",
    "hopelessness": "Hopelessness",
    "hopeless": "Hopelessness",
    "crisis concern": "Crisis concern",
    "crisis": "Crisis concern",
    "suicidal": "Crisis concern",
}

_EMOTION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Crisis concern": (
        "suicide", "kill myself", "end my life", "don't want to live", "sethudanum",
        "saaganum", "poidanum pola", "தற்கொலை", "आत्महत्या", "no quiero vivir",
    ),
    "Hopelessness": (
        "hopeless", "no point", "nothing matters", "never get better", "give up",
        "interest eh illa", "life la interest", "nambikkai illa", "उम्मीद नहीं",
    ),
    "Stress": (
        "stress", "stressed", "stresed", "overwhelmed", "pressure", "burnout",
        "deadline", "workload", "tension", "pareshan", "azhutham", "மன அழுத்தம்",
        "तनाव", "ఒత్తిడి", "estrés", "stressé", "gestresst", "ストレス", "压力", "ضغط",
    ),
    "Anxiety": (
        "anxious", "anxiety", "anxous", "worried", "worry", "panic", "nervous",
        "overthinking", "uneasy", "restless", "kavalai", "kavalaiya", "கவலை",
        "चिंता", "घबराहट", "ఆందోళన", "ഉത്കണ്ഠ", "ansiedad", "anxieux", "不安", "قلق",
    ),
    "Fear": (
        "fear", "afraid", "scared", "scard", "terrified", "frightened",
        "bayam", "bayama", "bhay", "bhayam", "dar", "darr", "pedi", "பயம்",
        "डर", "భయం", "ഭയം", "miedo", "peur", "angst", "怖い",
    ),
    "Sad": (
        "sad", "down", "cry", "crying", "heartbroken", "upset", "hurt", "grief",
        "empty", "miserable", "kastama", "kashtama", "sogam", "dukh", "dukhi",
        "udaas", "badhaga", "baadhaga", "vishamam", "mon kharap", "கஷ்டம்",
        "சோகம்", "दुख", "उदास", "బాధ", "బాధగా", "ദുഃഖം", "triste", "traurig",
        "悲しい", "难过", "حزين",
    ),
    "Loneliness": (
        "lonely", "lonley", "alone", "isolated", "left out", "nobody cares",
        "nobody understands", "ignored me", "yaarume", "thanimai", "akela",
        "ekla", "தனிமை", "யாருமே", "अकेला", "ఒంటరి", "ഒറ്റയ്ക്ക്", "solo",
        "seul", "einsam", "寂しい", "وحيد",
    ),
    "Anger": (
        "angry", "mad", "furious", "frustrated", "irritated", "annoyed", "hate",
        "rage", "kovam", "kobam", "gussa", "கோபம்", "गुस्सा", "కోపం",
        "ദേഷ്യം", "enojado", "fâché", "wütend",
    ),
    "Happy": (
        "happy", "great", "good", "glad", "excited", "grateful", "thankful",
        "relieved", "proud", "joy", "sandhosham", "santhosham", "nalla",
        "khush", "khushi", "santosham", "bhalo", "சந்தோஷம்", "खुश", "సంతోషం",
        "feliz", "heureux", "glücklich", "嬉しい", "开心", "سعيد",
    ),
}

_NON_NAME_WORDS: set[str] = {
    "a", "an", "the", "i", "me", "my", "stressed", "stresed", "sad", "happy",
    "anxious", "angry", "afraid", "scared", "tired", "lonely", "confused",
    "worried", "nervous", "upset", "fine", "good", "okay", "ok", "great",
    "feeling", "very", "so", "really", "not", "just", "here", "sorry",
    "going", "studying", "working", "romba", "konjam", "bahut", "bohot",
    "pareshan", "udaas", "khush", "alone", "lost", "stuck", "bored",
    "depressed", "hopeless", "overwhelmed", "exhausted", "drained", "triste",
}

_TANGLISH_MARKERS: tuple[str, ...] = (
    "enaku", "enakku", "naan", "nan", "iruku", "irukku", "iruken", "irukken",
    "irukka", "irukkiya", "irukinga", "romba", "rompa", "kastama", "kashtama",
    "kastam", "kashtam", "kavalai", "kavalaiya", "bayam", "bayama",
    "therila", "theriyala", "theriyalai", "theriyum", "panrathu", "panrathune",
    "pannurathu", "pannuradhu", "pandradhu", "pannu", "pannuva", "pannama",
    "panna", "panra", "pannum", "pannalam", "kekkuren", "sollu", "sollunga",
    "sollala", "konjam", "yaarume", "purinjika", "purinjukka", "puriyala",
    "puriyuthu", "puriyudhu", "maatanga", "matanga", "poidanum", "thonuthu",
    "thonudhu", "sethudanum", "enna", "aachu", "edhu", "ungalukku", "unakku",
    "unoda", "unnoda", "namma", "pesalam", "illa", "illai", "nalla",
    "sandhosham", "santhosham", "thanimai", "pola", "veetla", "neeyum",
    "seri", "sari", "sariya", "sari illa", "sariyilla", "manasu", "manasuku",
    "oru maari", "maari", "madhiri", "maadhiri", "mudiyala", "mudiyalai",
    "pudikala", "pidikala", "pidikkala", "venam", "vendam", "vendaam",
    "vanakkam", "vanakam", "epdi", "eppadi", "aaguthu", "aagudhu",
    "thookam", "thukkam", "varala", "varalai", "valikuthu", "valikkuthu",
    "kovam", "kobam", "machi", "machan", "kooda",
    "stress ah", "stressed ah", "tired ah", "happy ah", "sad ah",
    "lonely ah", "mood off ah", "interest eh", "life la", "ah iruku",
    "ah irukku", "ah iruken", "ah irukken", "nu therila", "nu theriyala",
)

_ROMANIZED_HINDI_MARKERS: tuple[str, ...] = (
    "mujhe", "mujhko", "bahut", "bohot", "pareshan", "pareshani",
    "tension hai", "samajh", "nahi", "nahin", "hoon", "hun", "kya", "aap",
    "baat", "udaas", "akela", "akeli", "khush", "dard", "karna", "chahta",
    "chahti", "mein", "mera", "meri", "ho raha", "ho rahi", "raha hai",
    "rahi hai", "lag raha", "lag rahi", "neend", "mann", "takleef",
    "mushkil", "theek", "accha", "acha", "kyun", "kuch", "zyada",
)

_ROMANIZED_TELUGU_MARKERS: tuple[str, ...] = (
    "naku", "naaku", "chala", "chaala", "badhaga", "baadhaga", "undi", "undhi",
    "emiti", "ento", "ardham", "kavatledu", "bhayam", "santosham", "nenu", "meeru",
)

_ROMANIZED_MALAYALAM_MARKERS: tuple[str, ...] = (
    "enikku", "enikk", "valare", "vishamam", "veshamam", "aanu", "anu",
    "enthu", "manasilakunnilla", "pedi", "santhosham", "njan", "ningal",
)

_ROMANIZED_BENGALI_MARKERS: tuple[str, ...] = (
    "amar", "khub", "mon kharap", "kharap", "bhalo", "kosto", "korbo",
    "bujhte", "parchi", "ekla", "ami", "tumi", "apni",
)

_ROMANIZED_KANNADA_MARKERS: tuple[str, ...] = (
    "nanage", "tumba", "thumba", "kashta", "kasta", "bayavagide",
    "gottilla", "gottagthilla", "hegiddira", "chennagilla", "aagthilla",
)

_ROMANIZED_MARATHI_MARKERS: tuple[str, ...] = (
    "mala", "khup", "khoop", "tras", "vatat", "vaat", "ahe", "kalat nahi",
)

_TRADITIONAL_CJK_CHARS = set("這們來說時會國學愛體點問關開見長實發過動經頭種現進")

_AMBIGUOUS_SHORT_TOKENS: set[str] = {
    "hi", "hii", "hiii", "hlo", "helo", "hello", "hey", "hy", "yo", "sup", "wassup",
    "gm", "gn", "mrng", "morn", "evng", "goodmorning", "goodnight",
    "ok", "okay", "okayy", "okayyy", "oki", "okie", "k", "kk",
    "yes", "yess", "yeah", "yep", "yup", "ya", "no", "noo", "nope", "nah",
    "hmm", "hm", "uh", "um", "aha", "oh", "ohh", "m", "mm", "s",
    "why", "y", "what", "wat", "wht", "how", "hw", "r", "u", "ur", "i", "am", "im", "its",
    "thanks", "thank", "you", "tq", "ty", "thx", "tnx", "thnks", "sure",
    "please", "pls", "plz", "sorry", "sry", "srry",
    "nothing", "nothin", "ntg", "nthg", "fine", "alright", "aight",
    "good", "gud", "gd", "bad", "nice", "cool", "super", "bye", "byee", "tc",
}


class GeminiNotConfiguredError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing or left as a placeholder."""


class AIServiceError(RuntimeError):
    """Raised when the Gemini API returns an error, times out, or cannot be reached."""


def get_api_key() -> str:
    raw = os.getenv("GEMINI_API_KEY", "").strip()
    if (raw.startswith('"') and raw.endswith('"')) or (raw.startswith("'") and raw.endswith("'")):
        raw = raw[1:-1].strip()
    if raw.lower().startswith("bearer "):
        raw = raw[7:].strip()
    return raw


def get_model_name() -> str:
    raw = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_FREE_GEMINI_MODEL
    if raw.startswith("models/"):
        raw = raw[len("models/") :]
    return raw


def get_temperature() -> float:
    try:
        val = float(os.getenv("GEMINI_TEMPERATURE", "0.65"))
        return max(0.0, min(1.5, val))
    except ValueError:
        return 0.65


def get_max_tokens() -> int:
    try:
        val = int(os.getenv("GEMINI_MAX_TOKENS", "320"))
        return max(80, min(1200, val))
    except ValueError:
        return 320


def get_timeout() -> float:
    try:
        val = float(os.getenv("GEMINI_TIMEOUT", "60.0"))
        return max(5.0, min(120.0, val))
    except ValueError:
        return 60.0


def is_gemini_configured() -> bool:
    key = get_api_key()
    if not key:
        return False
    return key.lower() not in {
        "your_gemini_api_key_here",
        "your_api_key_here",
        "gemini_api_key_here",
        "changeme",
        "none",
    }


def get_gemini_client() -> genai.Client:
    if not is_gemini_configured():
        raise GeminiNotConfiguredError(
            "MindCare AI is not connected to Google Gemini yet. Please configure GEMINI_API_KEY in MindCare/backend/.env."
        )
    timeout_ms = int(get_timeout() * 1000)
    return genai.Client(
        api_key=get_api_key(),
        http_options=genai_types.HttpOptions(timeout=timeout_ms),
    )


_VERIFIED_MODEL_CACHE: dict[tuple[str, str], str] = {}
DEFAULT_FREE_GEMINI_MODEL = "gemini-3.5-flash-lite"
FREE_TIER_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
)
_DISALLOWED_MODEL_TOKENS: tuple[str, ...] = (
    "pro",
    "ultra",
    "imagen",
    "image",
    "nano-banana",
    "omni",
    "veo",
    "embed",
    "tts",
    "robotics",
    "computer-use",
    "deep-research",
)


def is_free_tier_model(model_name: str) -> bool:
    """Ensure only zero-cost Google AI Studio Flash / Flash-Lite chat models are selected."""
    cleaned = model_name.strip().lower()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    if not cleaned or any(tok in cleaned for tok in _DISALLOWED_MODEL_TOKENS):
        return False
    return cleaned in FREE_TIER_GEMINI_MODELS or "flash" in cleaned


def _is_auth_api_error(exc: genai_errors.APIError) -> bool:
    code = getattr(exc, "code", None)
    msg = f"{getattr(exc, 'status', '')} {getattr(exc, 'message', '')} {exc}".lower()
    if code in {401, 403}:
        return True
    if code == 400 and any(tok in msg for tok in ("api_key", "api key", "key not valid", "invalid key")):
        return True
    return any(tok in msg for tok in ("api_key_invalid", "api key not valid", "unauthenticated"))


def map_gemini_error(exc: Exception, model: str = "") -> AIServiceError:
    """Map Gemini SDK / transport exceptions to safe, honest user-facing messages."""
    if isinstance(exc, AIServiceError):
        return exc
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException, httpx.RequestError, ConnectionError, OSError)):
        return AIServiceError("The Gemini AI service timed out or could not be reached. Please try again.")
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        msg = f"{getattr(exc, 'status', '')} {getattr(exc, 'message', '')} {exc}".lower()
        if _is_auth_api_error(exc):
            return AIServiceError(
                "Your Gemini API key appears invalid, expired, or unauthorized. Please check GEMINI_API_KEY in MindCare/backend/.env."
            )
        if code == 404 or "not found" in msg:
            return AIServiceError(
                f"The configured free-tier Gemini model '{model or get_model_name()}' is not available to your account."
            )
        if code == 429 or "resource_exhausted" in msg or "quota" in msg or "rate" in msg:
            return AIServiceError(
                "The Gemini Free API rate limit or free-tier quota was reached. Please wait a moment and try again."
            )
        if code in {408, 503, 504} or "unavailable" in msg or "deadline" in msg:
            return AIServiceError("The Gemini AI service timed out or is temporarily busy. Please try again.")
        return AIServiceError("The Gemini AI service returned an unexpected error. Please try again.")
    return AIServiceError("The Gemini AI service could not complete the request. Please try again.")


async def resolve_verified_model(client: genai.Client) -> str:
    """Validate and select a free-tier eligible Gemini model available to the configured account."""
    preferred = get_model_name()
    if not is_free_tier_model(preferred):
        raise AIServiceError(
            f"Model '{preferred}' is blocked because MindCare is restricted to Google AI Studio free-tier Flash text models (e.g. gemini-3.5-flash-lite)."
        )

    cache_key = (get_api_key()[:12], preferred)
    if cache_key in _VERIFIED_MODEL_CACHE:
        return _VERIFIED_MODEL_CACHE[cache_key]

    available_ids: set[str] = set()
    try:
        pager = await asyncio.wait_for(client.aio.models.list(), timeout=get_timeout())
        async for model_info in pager:
            raw_name = (getattr(model_info, "name", "") or "").strip()
            if raw_name.startswith("models/"):
                raw_name = raw_name[len("models/") :]
            actions = getattr(model_info, "supported_actions", None) or []
            if raw_name and (not actions or "generateContent" in actions):
                available_ids.add(raw_name)
    except genai_errors.APIError as exc:
        if _is_auth_api_error(exc):
            raise AIServiceError(
                "Authentication with Gemini failed. Please verify your GEMINI_API_KEY in MindCare/backend/.env."
            ) from exc
        return preferred
    except Exception:
        return preferred

    if not available_ids or (preferred in available_ids and is_free_tier_model(preferred)):
        _VERIFIED_MODEL_CACHE[cache_key] = preferred
        return preferred

    for candidate in FREE_TIER_GEMINI_MODELS:
        if candidate in available_ids and is_free_tier_model(candidate):
            _VERIFIED_MODEL_CACHE[cache_key] = candidate
            return candidate

    _VERIFIED_MODEL_CACHE[cache_key] = preferred
    return preferred


def get_script_style(language: str) -> str:
    return _SCRIPT_BY_LANGUAGE.get(language, "Native Script / User Style")


def _collapse_elongated(word: str) -> str:
    return re.sub(r"(.)\1{2,}", r"\1", word)


def _collapse_all_repeats(word: str) -> str:
    return re.sub(r"(.)\1+", r"\1", word)


def _is_ambiguous_token(word: str) -> bool:
    collapsed = _collapse_elongated(word)
    deduped = _collapse_all_repeats(word)
    return word in _AMBIGUOUS_SHORT_TOKENS or collapsed in _AMBIGUOUS_SHORT_TOKENS or deduped in _AMBIGUOUS_SHORT_TOKENS


def detect_explicit_language_request(text: str) -> str | None:
    """Detect when a user explicitly asks to switch the conversation language."""
    cleaned = " ".join(text.strip().split())
    lowered = cleaned.lower()

    switch_patterns = (
        re.compile(r"\b(?:speak|talk|reply|respond|chat|write|switch|change(?:\s+language)?|continue)\s+(?:to|in)\s+([A-Za-z\s\(\)-]{2,32})", re.IGNORECASE),
        re.compile(r"\b(?:in|use)\s+(english|tamil|tanglish|hindi|romanized\s+hindi|hinglish|telugu|romanized\s+telugu|malayalam|romanized\s+malayalam|kannada|bengali|romanized\s+bengali|marathi|gujarati|punjabi|urdu|odia|assamese|nepali|spanish|french|german|portuguese|italian|dutch|russian|arabic|chinese|japanese|korean|thai|vietnamese|indonesian|malay|filipino|turkish|persian|hebrew|greek|polish|ukrainian|swahili|sinhala|burmese|khmer|lao)\b", re.IGNORECASE),
        re.compile(r"\b(tamil|tanglish|english|hindi|telugu|malayalam|kannada|bengali|marathi)\s+(?:la|lo|mein|me)\s+(?:pesu|pesunga|baat\s+karo|sollu|sollunga|reply(?:\s+pannu)?|matladu)\b", re.IGNORECASE),
    )

    alias_map = {
        "hinglish": "Romanized Hindi",
        "romanized hindi": "Romanized Hindi",
        "romanized telugu": "Romanized Telugu",
        "romanized malayalam": "Romanized Malayalam",
        "romanized bengali": "Romanized Bengali",
        "chinese": "Chinese (Simplified)",
        "traditional chinese": "Chinese (Traditional)",
        "simplified chinese": "Chinese (Simplified)",
        "tagalog": "Filipino",
    }

    for pattern in switch_patterns:
        match = pattern.search(lowered)
        if match:
            candidate = match.group(1).strip(" .,!?")
            candidate = re.sub(r"\s+(?:please|now|only|from\s+now)$", "", candidate).strip()
            if candidate in alias_map:
                return alias_map[candidate]
            for item in LANGUAGE_CATALOG:
                if item["code"].lower() == candidate:
                    return item["code"]
            if len(candidate) >= 3 and candidate not in {"detail", "short", "brief", "simple"}:
                return candidate.title()
    return None


def detect_language_and_script(text: str, fallback_language: str = "") -> tuple[str, str]:
    """Detect language, script, and Romanized transliteration from text."""
    cleaned = text.strip()
    if not cleaned:
        lang = fallback_language or "English"
        return lang, get_script_style(lang)

    # 1. Script detection
    if re.search(r"[\u0B80-\u0BFF]", cleaned):
        return "Tamil", "Tamil Script"
    if re.search(r"[\u0C00-\u0C7F]", cleaned):
        return "Telugu", "Telugu Script"
    if re.search(r"[\u0D00-\u0D7F]", cleaned):
        return "Malayalam", "Malayalam Script"
    if re.search(r"[\u0C80-\u0CFF]", cleaned):
        return "Kannada", "Kannada Script"
    if re.search(r"[\u0A80-\u0AFF]", cleaned):
        return "Gujarati", "Gujarati Script"
    if re.search(r"[\u0A00-\u0A7F]", cleaned):
        return "Punjabi", "Gurmukhi Script"
    if re.search(r"[\u0B00-\u0B7F]", cleaned):
        return "Odia", "Odia Script"
    if re.search(r"[\u0980-\u09FF]", cleaned):
        return ("Assamese", "Bengali-Assamese Script") if any(ch in cleaned for ch in ("ৰ", "ৱ")) else ("Bengali", "Bengali Script")
    if re.search(r"[\u0900-\u097F]", cleaned):
        if any(w in cleaned for w in ("मला", "आहे", "नाही", "खूप", "तुम्ही", "माझं")):
            return "Marathi", "Devanagari"
        if any(w in cleaned for w in ("मलाई", "तपाईं", "छैन", "धेरै", "गर्न")):
            return "Nepali", "Devanagari"
        return "Hindi", "Devanagari"
    if re.search(r"[\u0600-\u06FF]", cleaned):
        if any(ch in cleaned for ch in ("ے", "ہ", "ٹ", "ڈ", "ڑ")):
            return "Urdu", "Arabic-Urdu Script"
        if any(ch in cleaned for ch in ("پ", "چ", "ژ", "گ")):
            return "Persian", "Persian Script"
        return "Arabic", "Arabic Script"
    if re.search(r"[\u0590-\u05FF]", cleaned):
        return "Hebrew", "Hebrew Script"
    if re.search(r"[\u0400-\u04FF]", cleaned):
        return ("Ukrainian", "Cyrillic Script") if any(ch in cleaned for ch in ("ї", "є", "ґ", "і", "Ї", "Є")) else ("Russian", "Cyrillic Script")
    if re.search(r"[\u0370-\u03FF]", cleaned):
        return "Greek", "Greek Script"
    if re.search(r"[\uAC00-\uD7AF\u1100-\u11FF]", cleaned):
        return "Korean", "Hangul"
    if re.search(r"[\u3040-\u30FF]", cleaned):
        return "Japanese", "Japanese Kana/Kanji"
    if re.search(r"[\u4E00-\u9FFF]", cleaned):
        return ("Chinese (Traditional)", "Traditional Chinese") if any(ch in _TRADITIONAL_CJK_CHARS for ch in cleaned) else ("Chinese (Simplified)", "Simplified Chinese")
    if re.search(r"[\u0E00-\u0E7F]", cleaned):
        return "Thai", "Thai Script"
    if re.search(r"[\u0D80-\u0DFF]", cleaned):
        return "Sinhala", "Sinhala Script"
    if re.search(r"[\u1000-\u109F]", cleaned):
        return "Burmese", "Burmese Script"
    if re.search(r"[\u1780-\u17FF]", cleaned):
        return "Khmer", "Khmer Script"
    if re.search(r"[\u0E80-\u0EFF]", cleaned):
        return "Lao", "Lao Script"

    # 2. Romanized / Transliterated Latin languages
    lowered = f" {' '.join(cleaned.lower().split())} "

    if sum(1 for m in _TANGLISH_MARKERS if re.search(rf"\b{re.escape(m)}\b", lowered)) >= 1:
        return "Tanglish", "Latin (Transliterated Tamil)"

    hindi_hits = sum(1 for m in _ROMANIZED_HINDI_MARKERS if re.search(rf"\b{re.escape(m)}\b", lowered))
    if hindi_hits >= 2 or (hindi_hits == 1 and any(w in lowered for w in ("mujhe", "pareshan", "udaas", "bahut"))):
        return "Romanized Hindi", "Latin (Transliterated Hindi)"

    telugu_hits = sum(1 for m in _ROMANIZED_TELUGU_MARKERS if re.search(rf"\b{re.escape(m)}\b", lowered))
    if telugu_hits >= 2 or (telugu_hits == 1 and any(w in lowered for w in ("badhaga", "baadhaga", "naku", "naaku"))):
        return "Romanized Telugu", "Latin (Transliterated Telugu)"

    mal_hits = sum(1 for m in _ROMANIZED_MALAYALAM_MARKERS if re.search(rf"\b{re.escape(m)}\b", lowered))
    if mal_hits >= 2 or (mal_hits == 1 and any(w in lowered for w in ("enikku", "vishamam", "veshamam"))):
        return "Romanized Malayalam", "Latin (Transliterated Malayalam)"

    ben_hits = sum(1 for m in _ROMANIZED_BENGALI_MARKERS if re.search(rf"\b{re.escape(m)}\b", lowered))
    if ben_hits >= 2 or "mon kharap" in lowered:
        return "Romanized Bengali", "Latin (Transliterated Bengali)"

    kan_hits = sum(1 for m in _ROMANIZED_KANNADA_MARKERS if re.search(rf"\b{re.escape(m)}\b", lowered))
    if kan_hits >= 2 or (kan_hits == 1 and any(w in lowered for w in ("nanage", "bayavagide", "chennagilla", "gottagthilla"))):
        return "Romanized Kannada", "Latin (Transliterated Kannada)"

    mar_hits = sum(1 for m in _ROMANIZED_MARATHI_MARKERS if re.search(rf"\b{re.escape(m)}\b", lowered))
    if mar_hits >= 2 or (mar_hits == 1 and any(w in lowered for w in ("mala", "vatat", "kalat nahi"))):
        return "Romanized Marathi", "Latin (Transliterated Marathi)"

    latin_cues: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
        ("Spanish", ("estoy", "siento", "tengo", "ansiedad", "triste", "hola", "ayuda", "muy", "estresado", "quiero", "vivir", "vida", "quitarme", "dolor", "más"), ("estoy", "quiero", "quitarme", "ansiedad")),
        ("French", ("je suis", "très", "triste", "fatigué", "bonjour", "anxieux", "merci", "stressé", "j'ai", "mourir", "suis"), ("je suis", "anxieux", "bonjour")),
        ("German", ("ich bin", "traurig", "gestresst", "angst", "hallo", "hilfe", "fühle", "sterben"), ("ich bin", "gestresst", "traurig")),
        ("Portuguese", ("estou", "muito", "triste", "ansioso", "obrigado", "olá", "ajuda", "quero", "viver"), ("estou", "muito", "obrigado")),
        ("Italian", ("sono", "molto", "triste", "ansia", "ciao", "aiuto", "voglio"), ("sono molto", "ansia", "ciao")),
        ("Dutch", ("ik ben", "verdrietig", "gestrest", "hallo", "hulp"), ("ik ben", "verdrietig")),
        ("Turkish", ("çok", "üzgünüm", "stresli", "merhaba", "yardım"), ("üzgünüm", "stresli")),
        ("Indonesian", ("saya", "sedih", "cemas", "tolong", "terima kasih"), ("terima kasih", "cemas")),
        ("Malay", ("saya", "risau", "sedih", "tolong"), ("risau",)),
        ("Filipino", ("ako", "malungkot", "tulong", "kumusta"), ("malungkot", "kumusta")),
        ("Swahili", ("habari", "huzuni", "msaada"), ("huzuni", "msaada")),
        ("Vietnamese", ("tôi", "buồn", "căng thẳng", "giúp"), ("tôi", "căng thẳng")),
        ("Polish", ("jestem", "smutny", "pomocy", "cześć"), ("jestem", "smutny")),
    )

    best_lang = ""
    best_score = 0
    for lang_name, words, strong_words in latin_cues:
        hits = sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", lowered))
        strong_hits = sum(1 for w in strong_words if re.search(rf"\b{re.escape(w)}\b", lowered))
        score = hits + (strong_hits * 2)
        if (hits >= 2 or strong_hits >= 1) and score > best_score:
            best_score = score
            best_lang = lang_name

    if best_lang:
        return best_lang, "Latin"

    if re.search(r"[a-zA-Z]", cleaned):
        return "English", "Latin"

    lang = fallback_language or "English"
    return lang, get_script_style(lang)


def is_ambiguous_short_message(text: str) -> bool:
    """Return True when a short/emoji message has no clear language signal."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return True
    # Any non-ASCII letter (not emoji) provides script signal
    if re.search(r"[\u00C0-\u024F\u0370-\u1FFF\u2C00-\uD7AF\u4E00-\u9FFF]", cleaned):
        return False
    lowered = f" {cleaned.lower()} "
    if any(re.search(rf"\b{re.escape(m)}\b", lowered) for m in _TANGLISH_MARKERS):
        return False
    if any(re.search(rf"\b{re.escape(m)}\b", lowered) for m in _ROMANIZED_HINDI_MARKERS):
        return False
    if any(re.search(rf"\b{re.escape(m)}\b", lowered) for m in _ROMANIZED_TELUGU_MARKERS):
        return False
    if any(re.search(rf"\b{re.escape(m)}\b", lowered) for m in _ROMANIZED_MALAYALAM_MARKERS):
        return False
    if any(re.search(rf"\b{re.escape(m)}\b", lowered) for m in _ROMANIZED_BENGALI_MARKERS):
        return False

    words = re.findall(r"[a-zA-Z]+", cleaned.lower())
    if not words:
        return True
    if any(re.search(rf"\b{re.escape(m)}\b", lowered) for m in _ROMANIZED_KANNADA_MARKERS):
        return False
    if any(re.search(rf"\b{re.escape(m)}\b", lowered) for m in _ROMANIZED_MARATHI_MARKERS):
        return False
    return len(words) <= 3 and all(_is_ambiguous_token(w) for w in words)


def resolve_conversation_language(
    message: str,
    *,
    conversation: dict[str, Any] | None = None,
) -> tuple[str, str, bool, bool]:
    """Automatic first-message language detection with permanent conversation lock.

    Rules:
    - Detect language ONLY at the beginning of a new conversation (first meaningful message).
    - Save `conversation_language` and `script_style` permanently for that conversation.
    - Short ambiguous messages ("hi", "okay", "yes", "hmm", emojis) never overwrite or prematurely lock a language.
    - Only switch when the user explicitly requests a language change ("Change to English.", "Ippo Tamil la pesu.").

    Returns:
        (active_language, script_style, language_locked, is_explicit_switch)
    """
    conv = conversation or {}
    locked = bool(conv.get("language_locked"))
    locked_lang = (conv.get("conversation_language") or conv.get("detected_language") or "").strip()
    locked_script = (conv.get("script_style") or "").strip()

    # 1. Explicit in-message switch request
    explicit_switch = detect_explicit_language_request(message)
    if explicit_switch:
        return explicit_switch, get_script_style(explicit_switch), True, True

    # 2. Permanent lock already established -> NEVER switch automatically
    if locked and locked_lang:
        return locked_lang, locked_script or get_script_style(locked_lang), True, False

    # 3. Ambiguous short/emoji opener before first meaningful message -> defer locking
    if is_ambiguous_short_message(message):
        return "", "", False, False

    # 4. First meaningful user message -> detect and permanently lock!
    detected_lang, detected_script = detect_language_and_script(message)
    return detected_lang, detected_script, True, False


def extract_user_name(text: str) -> str | None:
    cleaned = " ".join(text.strip().split())
    patterns = (
        re.compile(r"\b(?:my\s+name\s+is|call\s+me)\s+([A-Za-z]{2,24})\b", re.IGNORECASE),
        re.compile(r"\b(?:i\s+am|i'm|im)\s+([A-Z][a-z]{1,20})\b"),
        re.compile(r"\b(?:en\s+(?:peru|peyar)|naan)\s+([A-Za-z]{2,24})\b", re.IGNORECASE),
        re.compile(r"\b(?:mera\s+naam)\s+([A-Za-z]{2,24})\b", re.IGNORECASE),
        re.compile(r"என்\s*பெயர்\s*([^\s,.!?]{2,20})"),
    )
    for pattern in patterns:
        match = pattern.search(cleaned)
        if match:
            candidate = match.group(1).strip(".,!? ")
            if candidate.lower() not in _NON_NAME_WORDS:
                return candidate.capitalize() if candidate.isascii() else candidate
    return None


def classify_emotion_multilingual(text: str) -> str:
    """Classify text into one of the 10 non-clinical emotion categories."""
    lowered = text.lower()
    scores: dict[str, int] = {emotion: 0 for emotion in ALLOWED_EMOTIONS}

    for emotion, keywords in _EMOTION_KEYWORDS.items():
        for kw in keywords:
            if kw.isascii():
                if re.search(rf"\b{re.escape(kw)}\b", lowered):
                    scores[emotion] += 1
            else:
                if kw in text:
                    scores[emotion] += 1

    best = max(scores, key=lambda name: scores[name])
    return "Neutral" if scores[best] == 0 else best


def normalize_emotion(raw_emotion: str | None, fallback_text: str = "") -> str:
    if raw_emotion:
        cleaned = raw_emotion.strip().lower()
        if cleaned in _EMOTION_ALIASES:
            return _EMOTION_ALIASES[cleaned]
    return classify_emotion_multilingual(fallback_text)


def _is_transient_gemini_error(exc: Exception) -> bool:
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException, httpx.RequestError, ConnectionError, OSError)):
        return True
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        msg = f"{getattr(exc, 'status', '')} {getattr(exc, 'message', '')} {exc}".lower()
        return code in {408, 503, 504} or "unavailable" in msg or "deadline" in msg
    return False


def _build_gemini_contents(
    user_message: str,
    conversation_history: list[dict[str, Any]],
    *,
    max_history: int = 10,
) -> list[genai_types.Content]:
    contents: list[genai_types.Content] = []
    for msg in conversation_history[-max_history:]:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            contents.append(
                genai_types.Content(
                    role="user" if role == "user" else "model",
                    parts=[genai_types.Part.from_text(text=content)],
                )
            )
    contents.append(
        genai_types.Content(
            role="user",
            parts=[genai_types.Part.from_text(text=user_message.strip())],
        )
    )
    return contents


def _build_counseling_system_prompt(
    *,
    target_language: str,
    script_style: str,
    language_locked: bool,
    user_name: str,
    heuristic_emotion: str,
    is_explicit_switch: bool,
    stream_mode: bool = False,
) -> str:
    name_line = (
        f"User name: {user_name} (use naturally only when helpful)."
        if user_name
        else "No name shared; never invent personal details."
    )

    if language_locked and target_language:
        if target_language == "Tanglish":
            lang_block = (
                "LANGUAGE LOCK: Respond ONLY in Tanglish (natural spoken Tamil written purely with English A-Z letters). "
                'Example tone: "Ennaala purinjukka mudiyudhu. Ippo unakku stress varradhukku enna reason nu konjam solla mudiyuma?" '
                "NEVER output Tamil script, Malayalam script/words, Hindi words, or switch to full English sentences, even if the user uses English words like stress/exam."
            )
        elif target_language.startswith("Romanized "):
            lang_block = (
                f"LANGUAGE LOCK: Respond ONLY in {target_language} using purely English A-Z letters. "
                "NEVER switch to native Devanagari/regional script or full English, even if the user mixes short English words."
            )
        else:
            lang_block = (
                f"LANGUAGE LOCK: Respond ONLY in {target_language} ({script_style}). "
                "Never auto-switch or translate into English, even if the user mixes English/other words."
            )
        if is_explicit_switch:
            lang_block += f" Acknowledge the switch to {target_language} naturally."
    else:
        lang_block = (
            "LANGUAGE PENDING: The user only sent a short greeting or acknowledgment (e.g. hi, gud, ok). "
            "Reply briefly and warmly in simple casual English without forcing a topic or locking a language."
        )

    output_block = (
        f"""FORMAT FOR STREAMING:
Line 1 MUST be `EMOTION: <Neutral|Happy|Sad|Stress|Anxiety|Anger|Fear|Loneliness|Hopelessness|Crisis concern>` (signal: {heuristic_emotion}).
Line 2 onward: write ONLY your natural response in {target_language or 'the user language'} (no JSON, no markdown code blocks)."""
        if stream_mode
        else f"""EMOTION (separate from language; signal: {heuristic_emotion}):
One of: Neutral, Happy, Sad, Stress, Anxiety, Anger, Fear, Loneliness, Hopelessness, Crisis concern.
Return ONLY valid JSON:
{{"emotion":"<label>","language":"{target_language or 'English'}","script_style":"{script_style or 'Latin'}","reply":"<response>"}}"""
    )

    return f"""You are MindCare, an empathetic, clear AI mental wellbeing companion.

{lang_block}
- {name_line}
- Answer direct questions directly before a gentle follow-up (e.g., if asked "Neeyum enna judge pannuva?", reassure directly rather than asking a generic question).
- Use conversation history and pronouns accurately; never repeat questions or generic filler; keep replies concise (2-4 sentences, max 1 follow-up question).
- Wellbeing boundaries: NEVER diagnose illnesses, prescribe/change medication, or claim to be a human therapist. MindCare is not a replacement for professional care.
- Safety priority: If any self-harm/suicide risk appears, respond with empathy, ask if they are in immediate danger, encourage a trusted person, and share India Tele-MANAS 14416 & emergency 112.

{output_block}"""


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


async def generate_counseling_reply(
    user_message: str,
    conversation_history: list[dict[str, Any]],
    *,
    target_language: str,
    script_style: str,
    language_locked: bool,
    stored_user_name: str = "",
    is_explicit_switch: bool = False,
    client: genai.Client | None = None,
) -> dict[str, Any]:
    """Generate a real, dynamic, context-aware response using Google's free-tier Gemini API."""
    active_client = client or get_gemini_client()
    model = await resolve_verified_model(active_client)
    temperature = get_temperature()
    max_tokens = min(max(get_max_tokens(), 400), 600)

    extracted_name = extract_user_name(user_message)
    active_user_name = extracted_name or stored_user_name
    heuristic_emotion = classify_emotion_multilingual(user_message)

    system_prompt = _build_counseling_system_prompt(
        target_language=target_language,
        script_style=script_style,
        language_locked=language_locked,
        user_name=active_user_name,
        heuristic_emotion=heuristic_emotion,
        is_explicit_switch=is_explicit_switch,
        stream_mode=False,
    )
    contents = _build_gemini_contents(user_message, conversation_history)
    config = genai_types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
        max_output_tokens=max_tokens,
        response_mime_type="application/json",
    )

    response = None
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            response = await asyncio.wait_for(
                active_client.aio.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                ),
                timeout=get_timeout(),
            )
            break
        except Exception as exc:
            last_exc = exc
            if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) == 404:
                _VERIFIED_MODEL_CACHE.pop((get_api_key()[:12], get_model_name()), None)
                raise map_gemini_error(exc, model=model) from exc
            if attempt == 0 and _is_transient_gemini_error(exc):
                await asyncio.sleep(0.4)
                continue
            raise map_gemini_error(exc, model=model) from exc

    if response is None:
        raise map_gemini_error(last_exc or AIServiceError("Empty response"), model=model)

    raw_content = _strip_json_fences(getattr(response, "text", None) or "")
    if not raw_content:
        raise AIServiceError("The Gemini AI service returned an empty response. Please try again.")

    try:
        parsed = json.loads(raw_content)
        reply = str(parsed.get("reply", "")).strip()
        if not reply:
            raise ValueError("Missing reply")
        emotion = normalize_emotion(parsed.get("emotion"), user_message)
        detected_lang = target_language or str(parsed.get("language") or "English").strip()
        detected_script = script_style or str(parsed.get("script_style") or get_script_style(detected_lang)).strip()
        return {
            "reply": reply,
            "emotion": emotion,
            "language": detected_lang,
            "script_style": detected_script,
            "language_locked": language_locked,
            "mode": "gemini",
            "model": model,
            "user_name": active_user_name,
        }
    except (json.JSONDecodeError, ValueError, TypeError):
        return {
            "reply": raw_content,
            "emotion": heuristic_emotion,
            "language": target_language or "English",
            "script_style": script_style or "Latin",
            "language_locked": language_locked,
            "mode": "gemini",
            "model": model,
            "user_name": active_user_name,
        }


async def stream_counseling_reply(
    user_message: str,
    conversation_history: list[dict[str, Any]],
    *,
    target_language: str,
    script_style: str,
    language_locked: bool,
    stored_user_name: str = "",
    is_explicit_switch: bool = False,
    client: genai.Client | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Stream a real, context-aware counselling response from Google's free-tier Gemini API."""
    active_client = client or get_gemini_client()
    model = await resolve_verified_model(active_client)
    temperature = get_temperature()
    max_tokens = min(max(get_max_tokens(), 400), 600)

    extracted_name = extract_user_name(user_message)
    active_user_name = extracted_name or stored_user_name
    heuristic_emotion = classify_emotion_multilingual(user_message)

    system_prompt = _build_counseling_system_prompt(
        target_language=target_language,
        script_style=script_style,
        language_locked=language_locked,
        user_name=active_user_name,
        heuristic_emotion=heuristic_emotion,
        is_explicit_switch=is_explicit_switch,
        stream_mode=True,
    )
    contents = _build_gemini_contents(user_message, conversation_history)
    config = genai_types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
        max_output_tokens=max_tokens,
    )

    timeout_sec = get_timeout()
    emitted_any = False
    collected_parts: list[str] = []
    detected_emotion = heuristic_emotion

    for attempt in range(2):
        header_resolved = False
        header_buf = ""
        try:
            stream = await asyncio.wait_for(
                active_client.aio.models.generate_content_stream(
                    model=model,
                    contents=contents,
                    config=config,
                ),
                timeout=timeout_sec,
            )
            aiter = stream.__aiter__()
            while True:
                try:
                    chunk = await asyncio.wait_for(anext(aiter), timeout=timeout_sec)
                except StopAsyncIteration:
                    break
                text = getattr(chunk, "text", None) or ""
                if not text:
                    continue

                if not header_resolved:
                    header_buf += text
                    if "\n" in header_buf:
                        first_line, rest = header_buf.split("\n", 1)
                        header_resolved = True
                        if first_line.strip().upper().startswith("EMOTION:"):
                            raw_em = first_line.split(":", 1)[1].strip()
                            detected_emotion = normalize_emotion(raw_em, user_message)
                            to_emit = rest.lstrip("\r\n")
                        else:
                            to_emit = header_buf
                        if to_emit:
                            emitted_any = True
                            collected_parts.append(to_emit)
                            yield {"type": "delta", "text": to_emit}
                    elif len(header_buf) >= 24 and not "EMOTION:".startswith(header_buf.strip().upper()[:8]):
                        header_resolved = True
                        emitted_any = True
                        collected_parts.append(header_buf)
                        yield {"type": "delta", "text": header_buf}
                else:
                    emitted_any = True
                    collected_parts.append(text)
                    yield {"type": "delta", "text": text}

            if not header_resolved and header_buf:
                cleaned = header_buf.strip()
                if cleaned.upper().startswith("EMOTION:"):
                    detected_emotion = normalize_emotion(cleaned.split(":", 1)[1].strip(), user_message)
                else:
                    emitted_any = True
                    collected_parts.append(header_buf)
                    yield {"type": "delta", "text": header_buf}
            break
        except Exception as exc:
            if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) == 404:
                _VERIFIED_MODEL_CACHE.pop((get_api_key()[:12], get_model_name()), None)
                raise map_gemini_error(exc, model=model) from exc
            if not emitted_any and attempt == 0 and _is_transient_gemini_error(exc):
                await asyncio.sleep(0.4)
                continue
            raise map_gemini_error(exc, model=model) from exc

    full_reply = "".join(collected_parts).strip()
    if not full_reply:
        raise AIServiceError("The Gemini AI service returned an empty response. Please try again.")

    detected_lang = target_language or detect_language_and_script(user_message)[0]
    detected_script = script_style or get_script_style(detected_lang)
    yield {
        "type": "done",
        "reply": full_reply,
        "emotion": detected_emotion,
        "language": detected_lang,
        "script_style": detected_script,
        "language_locked": language_locked,
        "mode": "gemini",
        "model": model,
        "user_name": active_user_name,
    }
