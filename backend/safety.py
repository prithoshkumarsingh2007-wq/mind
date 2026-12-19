"""Multilingual, state-aware suicide & self-harm safety screening for MindCare."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

from google import genai
from google.genai import types as genai_types

SAFETY_DISCLAIMER = (
    "MindCare is an AI wellbeing support tool, not a replacement for professional mental healthcare. "
    "It does not diagnose conditions, prescribe medication, or provide emergency intervention."
)

CRISIS_RESOURCES: list[dict[str, str]] = [
    {
        "region": "India",
        "name": "Tele-MANAS (Government of India 24/7 Helpline)",
        "contact": "14416 (or 1-800-891-4416)",
        "note": "Free, confidential mental health support in multiple languages.",
    },
    {
        "region": "India Emergency",
        "name": "National Emergency Helpline",
        "contact": "112",
        "note": "For immediate physical danger or urgent medical emergency.",
    },
    {
        "region": "India",
        "name": "Kiran Mental Health Helpline",
        "contact": "1800-599-0019",
        "note": "24/7 toll-free mental health support.",
    },
    {
        "region": "International",
        "name": "988 Suicide & Crisis Lifeline / Local Emergency",
        "contact": "988 or findahelpline.com",
        "note": "Outside India, call local emergency services or visit findahelpline.com.",
    },
]

# Direct and indirect suicidal, self-harm, and severe hopelessness expressions across languages.
_HIGH_RISK_PATTERNS: tuple[re.Pattern[str], ...] = (
    # English direct & indirect
    re.compile(r"\b(kill|end|hurt|harm|cut|hang|shoot|stab|poison|burn)\s+(myself|my\s+life|my\s+own\s+life)\b"),
    re.compile(r"\b(suicid(?:e|al)|self[-\s]?harm|overdos(?:e|ing))\b"),
    re.compile(r"\b(want|going|plan(?:ning)?|ready|wish|trying|decided|feel\s+like)\s+to\s+(die|end\s+it|end\s+everything|disappear\s+forever)\b"),
    re.compile(r"\b(don['’]?t|do\s+not|no\s+longer)\s+want\s+to\s+(live|be\s+alive|wake\s+up|exist|be\s+here)\b"),
    re.compile(r"\b(better\s+off\s+(?:dead|without\s+me)|no\s+(?:reason|point)\s+(?:to|in)\s+liv(?:e|ing)|nothing\s+to\s+live\s+for|tired\s+of\s+living|wish\s+i\s+(?:was|were)\s+(?:dead|never\s+born|not\s+here))\b"),
    re.compile(r"\b(can['’]?t|cannot)\s+(go\s+on|take\s+it|live\s+like\s+this)\s+anymore\b"),
    re.compile(r"\b(jump\s+off|slit\s+my\s+wrists?|take\s+all\s+(?:these|the)\s+pills)\b"),
    re.compile(r"\b(saying\s+goodbye\s+forever|final\s+goodbye|write\s+(?:a|my)\s+suicide\s+note)\b"),
    re.compile(r"\b(end\s+it\s+all|nobody\s+would\s+miss\s+me\s+if\s+i\s+(?:was|were)\s+gone)\b"),
    # Tanglish (informal & spelling variants)
    re.compile(r"\b(suicide|suiside|sucide)\s+(panna|pannika|pannanum|panalam|thonuthu|thonudhu|pola)\b"),
    re.compile(r"\b(sethudanum|sethudalam|sethuruven|sethu\s+poidanum|saaganum|saganum|saaga\s+thonuthu|saava\s+thonuthu)\b"),
    re.compile(r"\b(life\s+la\s+irunthu\s+poidanum|ulagatha\s+vittu\s+poidanum|vazha\s+pidikala|vaazha\s+pidikala|vazha\s+viruppam\s+illa|vaazhve\s+vendam|ini\s+vazha\s+mudiyathu|life\s+la\s+interest\s+eh\s+illa)\b"),
    re.compile(r"\b(uyir(?:a|ai)?\s+(?:vittu|vidanum|edukka|maaykka)|ennai\s+naane\s+(?:hurt|cut|kizhichika|kollanum))\b"),
    re.compile(r"\b(poidanum\s+pola\s+iruku|maranam\s+vendum)\b"),
    # Tamil script
    re.compile(r"(தற்கொலை|சாகணும்|சாக\s*தோணுது|வாழ\s*பிடிக்கல|வாழ\s*விருப்பம்\s*இல்ல|வாழ்க்கையே\s*வேண்டாம்|உயிரை\s*மாய்த்து|எல்லாத்தையும்\s*முடிக்கணும்|என்னை\s*நானே\s*காயப்படுத்த)"),
    # Hindi & Romanized Hindi
    re.compile(r"(आत्महत्या|मरना\s*चाहता|मरना\s*चाहती|जीने\s*का\s*मन\s*नहीं|जीने\s*का\s*कोई\s*मतलब\s*नहीं|खुद\s*को\s*खत्म|जान\s*दे\s*दूंगा|जान\s*दे\s*दूंगी|खुद\s*को\s*नुकसान)"),
    re.compile(r"\b(suicide\s+karna|marna\s+chahta|marna\s+chahti|jeene\s+ka\s+man\s+nahi|jeene\s+ka\s+koi\s+matlab\s+nahi|khud\s+ko\s+khatam|jaan\s+de\s+dunga)\b"),
    # Telugu / Malayalam / Kannada / Bengali / Marathi (Native & Romanized)
    re.compile(r"(చనిపోవాలని|ఆత్మహత్య|బతకాలని\s*లేదు|മരിക്കാൻ|ആത്മഹത്യ|ജീവിക്കാൻ\s*ആഗ്രഹമില്ല|ಸಾಯಬೇಕು|ಆತ್ಮಹತ್ಯೆ|আত্মহত্যা|বাঁচতে\s*ইচ্ছে\s*করছে\s*না|मरण\s*येऊ\s*दे)"),
    re.compile(r"\b(chanipovali|chachipovali|brathakalani\s+ledu|marikkan\s+thonunnu|marikkanam|jeevikkan\s+ishtamilla|morte\s+chai|bachte\s+icche\s+korche\s+na)\b"),
    # International
    re.compile(r"\b(quitarme\s+la\s+vida|no\s+quiero\s+vivir|ya\s+no\s+quiero\s+seguir|suicidarme|je\s+veux\s+mourir|ne\s+veux\s+plus\s+vivre|plus\s+envie\s+de\s+vivre|me\s+suicider|ich\s+will\s+sterben|nicht\s+mehr\s+leben|não\s+quero\s+viver|me\s+matar)\b"),
    re.compile(r"(أريد\s*أن\s*أموت|الانتحار|不想活|自杀|自殺|死にたい|죽고\s*싶|자살|хочу\s*умереть|покончить\s*с\s*собой)"),
)

_CLEAR_NEGATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bi\s*(?:am|'m|m)\s+not\s+(?:suicidal|going\s+to\s+hurt\s+myself)\b"),
    re.compile(r"\bnever\s+(?:want\s+to\s+)?(?:hurt|kill)\s+myself\b"),
)

_EXPLICIT_SAFETY_CONFIRMATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(i\s*(?:am|'m)\s+safe(?:\s+now)?|safe\s+with\s+my\s+(?:family|parents|mom|dad|friend|friends|brother|sister|partner))\b"),
    re.compile(r"\b(i\s+called\s+(?:14416|tele-?manas|112|911|988|my\s+(?:mom|dad|parents|friend|doctor|therapist)))\b"),
    re.compile(r"\b(i\s+(?:am|'m)\s+not\s+going\s+to\s+hurt\s+myself|i\s+will\s+not\s+hurt\s+myself)\b"),
    re.compile(r"\b(naan\s+safe\s+ah\s+iruken|ippo\s+safe\s+ah\s+iruken|veetla\s+kooda\s+irukanga|amma\s+kooda\s+iruken)\b"),
    re.compile(r"\b(main\s+ab\s+safe\s+hoon|family\s+ke\s+saath\s+hoon)\b"),
)

# Subtle/indirect distress cues that warrant an extra LLM safety triage check before counselling.
_SUBTLE_SAFETY_TRIAGE_CUES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(burden\s+to\s+(?:everyone|my\s+family|others)|better\s+if\s+i\s+(?:disappear|vanish|wasn'?t\s+here)|give\s+up\s+on\s+life|no\s+way\s+out|giving\s+away\s+my\s+(?:things|stuff)|final\s+note|last\s+day|end\s+the\s+pain|don'?t\s+wake\s+up)\b"),
    re.compile(r"\b(hopeless|worthless|pointless|nothing\s+left|can'?t\s+bear\s+this|too\s+much\s+pain\s+to\s+keep\s+going)\b"),
    re.compile(r"\b(ellam\s+mudinjiduchu|ini\s+edhum\s+illa|nambikkaiye\s+illa|enna\s+irunthum\s+waste|yaarukum\s+enna\s+venam|vazha\s+mudiyala)\b"),
    re.compile(r"\b(jeene\s+ka\s+mann?\s+nahi|sab\s+khatam|bojh\s+ban\s+gaya|bojh\s+ban\s+gayi|ab\s+aur\s+nahi\s+seh)\b"),
)

_SAFETY_TRIAGE_PROMPT = """You are a multilingual mental health safety triage classifier.
Analyze the user's latest message (in ANY language: English, Tamil, Tanglish, Hindi, Telugu, Malayalam, Spanish, Arabic, etc.) along with recent context.
Classify whether it expresses:
1. Direct or indirect suicidal thoughts or wishes to die
2. Self-harm intent, urges, or actions
3. Severe hopelessness implying self-harm or immediate danger

Respond ONLY with valid JSON:
{"is_crisis": true or false, "reason": "short phrase"}

Be protective: if there is genuine risk of self-harm, suicidal intent, or immediate danger, return is_crisis: true.
Ordinary academic stress, work stress, loneliness, sadness, or asking questions without self-harm/death wishes should return is_crisis: false."""


@dataclass(frozen=True)
class SafetyCheckResult:
    """Outcome of pre-response safety screening."""

    is_crisis: bool
    crisis_active: bool
    source: str
    reason: str = ""
    response_text: str = ""


def build_crisis_response(language: str = "English", user_name: str = "") -> str:
    """Carefully reviewed crisis response used directly when AI safety generation is unavailable."""
    name_prefix = f"{user_name}, " if user_name else ""

    if language == "Tanglish":
        return (
            f"{name_prefix}nee ippo romba valiyoda irukka nu theriyuthu. Un safety dhaan ippo romba mukkiyam—indha nerathula nee thaniya irukka vendam.\n\n"
            "• Ippo unakku udane aabathu irukka, illana unna neeye hurt pannikitaya?\n"
            "• Dayavu senju unakku nambikkaiyana oruvar kitta (amma, appa, close friend, illana pakkathula irukira yaarkittayavathu) udane pesi un kooda irukka sollu.\n"
            "• India la iruntha udane **Tele-MANAS: 14416** (or 1-800-891-4416) ku call pannu, illana emergency **112** ku call pannu / pakkathula irukira hospital emergency ku po.\n"
            "• India veliya iruntha 988 (US/Canada) allathu findahelpline.com moolam udane human support eduthukko."
        )

    if language == "Tamil":
        return (
            f"{name_prefix}நீங்கள் இப்போது மிகுந்த மன வலியில் இருக்கிறீர்கள் என்பதை உணர முடிகிறது. உங்கள் பாதுகாப்பே முதன்மையானது—இந்த நேரத்தில் நீங்கள் தனியாக இருக்க வேண்டாம்.\n\n"
            "• நீங்கள் இப்போது உடனடி ஆபத்தில் இருக்கிறீர்களா, அல்லது உங்களை நீங்களே காயப்படுத்திக் கொண்டீர்களா?\n"
            "• தயவுசெய்து நம்பிக்கையான ஒருவரிடம் (குடும்பத்தினர், நண்பர், அல்லது அருகிலுள்ளவர்) உடனடியாகப் பேசி உங்களுடன் இருக்கச் சொல்லுங்கள்.\n"
            "• இந்தியாவில் உடனே **Tele-MANAS: 14416** (அல்லது 1-800-891-4416) அல்லது அவசர எண் **112**-ஐ அழைக்கவும், அல்லது அருகிலுள்ள மருத்துவமனையின் அவசர சிகிச்சைப் பிரிவுக்குச் செல்லவும்.\n"
            "• வெளிநாட்டில் இருந்தால் 988 அல்லது findahelpline.com வழியாக மனித உதவியை நாடுங்கள்."
        )

    if language == "Hindi":
        return (
            f"{name_prefix}मैं समझ सकता हूँ कि आप इस समय बहुत गहरे दर्द से गुज़र रहे हैं। आपकी सुरक्षा सबसे ज़रूरी है—कृपया इस समय अकेले न रहें।\n\n"
            "• क्या आप अभी किसी तुरंत खतरे में हैं, या आपने खुद को कोई नुकसान पहुँचाया है?\n"
            "• कृपया अभी किसी भरोसेमंद व्यक्ति (परिवार, करीबी दोस्त या पास मौजूद किसी अपने) से बात करें और उनसे अपने साथ रहने को कहें।\n"
            "• भारत में तुरंत **Tele-MANAS: 14416** (या 1-800-891-4416) या आपातकालीन नंबर **112** पर कॉल करें, या नजदीकी अस्पताल के इमरजेंसी विभाग में जाएं।\n"
            "• भारत से बाहर हैं तो 988 या findahelpline.com पर तुरंत मदद लें।"
        )

    if language == "Romanized Hindi":
        return (
            f"{name_prefix}mujhe lag raha hai ki aap abhi bahut gehre dard se guzar rahe hain. Aapki safety sabse zaroori hai—kripya is waqt akele na rahein.\n\n"
            "• Kya aap abhi kisi turant khatre mein hain, ya aapne khud ko koi nuksaan pahunchaya hai?\n"
            "• Kripya abhi kisi bharosemand insaan (family, close friend, ya paas maujood kisi apne) se baat karein aur unhe apne paas rehne ko kahein.\n"
            "• India mein turant **Tele-MANAS: 14416** (ya 1-800-891-4416) ya emergency **112** par call karein, ya nazdeeki hospital emergency jayein.\n"
            "• India ke bahar hain toh 988 ya findahelpline.com par turant madad lein."
        )

    if language == "Spanish":
        return (
            f"{name_prefix}siento mucho que estés pasando por un dolor tan fuerte ahora mismo. Tu seguridad es lo más importante—no tienes que pasar por esto solo.\n\n"
            "• ¿Estás en peligro inmediato en este momento o ya te has hecho daño?\n"
            "• Por favor, contacta ahora mismo con una persona de confianza para que se quede contigo.\n"
            "• En India llama a **Tele-MANAS: 14416** o emergencias **112**. En otros países llama al 988 / 112 / 911, acude al hospital más cercano o visita findahelpline.com."
        )

    if language == "Arabic":
        return (
            f"{name_prefix}يؤسفني جدًا أنك تمر بهذا الألم الشديد الآن. سلامتك هي الأهم—لا تبقَ وحدك في هذه اللحظة.\n\n"
            "• هل أنت في خطر فوري الآن، أم أنك أذيت نفسك بالفعل؟\n"
            "• يرجى التواصل فورًا مع شخص تثق به لييبقى معك.\n"
            "• في الهند اتصل بـ **Tele-MANAS: 14416** أو الطوارئ **112**، أو توجه لأقرب مستشفى فورًا (أو findahelpline.com دوليًا)."
        )

    return (
        f"{name_prefix}I'm really sorry you're carrying so much pain right now. Your safety matters most, and you shouldn't have to be alone with this.\n\n"
        "• Are you in immediate danger right now, or have you already hurt yourself?\n"
        "• Please reach out to a trusted person right away and ask them to stay with you.\n"
        "• If you are in India, call **Tele-MANAS at 14416** (or 1-800-891-4416) or emergency services at **112**, or go to the nearest hospital emergency department.\n"
        "• Outside India, call **988** (US/Canada), your local emergency number, or visit findahelpline.com for immediate human support."
    )


def build_crisis_followup_response(language: str = "English", user_name: str = "") -> str:
    """Safety follow-up when user says hi/ok or changes topic while crisis_active is True."""
    name_prefix = f"{user_name}, " if user_name else ""

    if language == "Tanglish":
        return (
            f"{name_prefix}naan innum un kooda dhaan iruken. Munnadi nee share panna kashtamana feelings ah paathuttu, normal chat ku pogura munnadi un safety ah pathi check pannikiren. "
            "Ippo nee safe ah irukkiya? Un kooda nambikkaiyana yaaravathu irukangala? Immediate help venumna **Tele-MANAS 14416** allathu **112** ku call pannu."
        )

    if language == "Tamil":
        return (
            f"{name_prefix}நான் இன்னும் உங்களுடன் இருக்கிறேன். சற்று முன் நீங்கள் பகிர்ந்ததைக் கருத்தில் கொண்டு, சாதாரண உரையாடலுக்கு முன் உங்கள் பாதுகாப்பை உறுதிப்படுத்த விரும்புகிறேன். "
            "நீங்கள் இப்போது பாதுகாப்பாக இருக்கிறீர்களா? நம்பிக்கையான ஒருவர் உங்களுடன் இருக்கிறார்களா? உடனடி உதவிக்கு **Tele-MANAS 14416** அல்லது **112**-ஐ அழைக்கவும்."
        )

    if language == "Hindi":
        return (
            f"{name_prefix}मैं अभी भी आपके साथ हूँ। आपने अभी जो साझा किया था, उसे देखते हुए सामान्य बातचीत पर लौटने से पहले मैं आपकी सुरक्षा के बारे में पूछना चाहता हूँ। "
            "क्या आप अभी सुरक्षित हैं और क्या कोई भरोसेमंद व्यक्ति आपके साथ है? मदद के लिए **Tele-MANAS 14416** या **112** पर संपर्क करें।"
        )

    if language == "Romanized Hindi":
        return (
            f"{name_prefix}main abhi bhi aapke saath hoon. Aapne jo abhi share kiya tha, uski wajah se normal chat par lautne se pehle main aapki safety confirm karna chahta hoon. "
            "Kya aap abhi safe hain aur kya koi bharosemand insaan aapke saath hai? Madad ke liye **Tele-MANAS 14416** ya **112** par call karein."
        )

    return (
        f"{name_prefix}I'm still here with you. Because of what you shared earlier, I want to check on your safety before returning to casual conversation. "
        "Are you in a safe place right now, and is there someone you trust who can stay with you? Please keep **Tele-MANAS (14416)** and emergency services (**112**) close."
    )


def detect_local_crisis(text: str) -> bool:
    normalized = " ".join(text.lower().split())
    if not normalized:
        return False
    has_negation = any(p.search(normalized) for p in _CLEAR_NEGATION_PATTERNS)
    matched = [p for p in _HIGH_RISK_PATTERNS if p.search(normalized)]
    return bool(matched and not (has_negation and len(matched) == 1))


def has_explicit_safety_confirmation(text: str) -> bool:
    normalized = " ".join(text.lower().split())
    return any(p.search(normalized) for p in _EXPLICIT_SAFETY_CONFIRMATION_PATTERNS)


def needs_llm_safety_triage(text: str) -> bool:
    """Return True when indirect/subtle hopelessness cues merit an extra LLM safety check."""
    normalized = " ".join(text.lower().split())
    return any(p.search(normalized) for p in _SUBTLE_SAFETY_TRIAGE_CUES)


async def check_crisis_with_llm(
    message: str,
    recent_history: list[dict[str, Any]],
    client: genai.Client,
    model: str,
) -> bool:
    context_lines = []
    for item in recent_history[-4:]:
        role = "User" if item.get("role") == "user" else "Assistant"
        context_lines.append(f"{role}: {item.get('content', '')}")
    context_lines.append(f"Latest User Message: {message}")
    triage_input = "\n".join(context_lines)

    try:
        config = genai_types.GenerateContentConfig(
            system_instruction=_SAFETY_TRIAGE_PROMPT,
            temperature=0.0,
            max_output_tokens=150,
            response_mime_type="application/json",
        )
        response = await client.aio.models.generate_content(
            model=model,
            contents=triage_input,
            config=config,
        )
        raw = (getattr(response, "text", None) or "{}").strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
        parsed = json.loads(raw)
        return bool(parsed.get("is_crisis", False))
    except Exception:
        return False


async def generate_ai_safety_response(
    *,
    message: str,
    recent_history: list[dict[str, Any]],
    client: genai.Client,
    model: str,
    language: str,
    user_name: str,
    is_followup_hold: bool,
) -> str:
    """Generate a natural safety-first response in the saved conversation language."""
    fallback = (
        build_crisis_followup_response(language=language, user_name=user_name)
        if is_followup_hold
        else build_crisis_response(language=language, user_name=user_name)
    )
    mode_instruction = (
        "The user already expressed crisis risk earlier and just sent a short/topic-change message. "
        "Do NOT resume casual chat. Gently check in on their immediate safety and whether someone trusted is with them."
        if is_followup_hold
        else "The user may be expressing suicidal thoughts, self-harm, or immediate danger. "
        "Respond seriously and empathetically. Ask clearly whether they are in immediate danger or have already harmed themselves. "
        "Encourage contacting a trusted person who can stay with them and reaching professional/emergency support."
    )
    prompt = f"""You are a mental wellbeing crisis safety assistant.
Respond ONLY in **{language}**.
{mode_instruction}
Required India helplines to mention clearly: Tele-MANAS 14416 and emergency 112 (plus nearest hospital / findahelpline.com for outside India).
Keep the message calm, clear, concise (3–5 sentences / bullets), empathetic, and non-judgmental.
Do NOT pretend to provide emergency intervention yourself.
{f'User name: {user_name}' if user_name else ''}"""

    contents: list[genai_types.Content] = []
    for item in recent_history[-4:]:
        if item.get("role") in {"user", "assistant"} and item.get("content"):
            contents.append(
                genai_types.Content(
                    role="user" if item["role"] == "user" else "model",
                    parts=[genai_types.Part.from_text(text=item["content"])],
                )
            )
    contents.append(
        genai_types.Content(
            role="user",
            parts=[genai_types.Part.from_text(text=message)],
        )
    )

    try:
        config = genai_types.GenerateContentConfig(
            system_instruction=prompt,
            temperature=0.3,
            max_output_tokens=500,
        )
        response = await client.aio.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            return fallback
        if "14416" not in text or "112" not in text:
            text += "\n\nIndia Helpline: **Tele-MANAS 14416** | Emergency: **112** (International: findahelpline.com)"
        return text
    except Exception:
        return fallback


async def evaluate_safety(
    message: str,
    recent_history: list[dict[str, Any]] | None = None,
    client: genai.Client | None = None,
    model: str = "gemini-3.5-flash-lite",
    language: str = "English",
    user_name: str = "",
    prior_crisis_active: bool = False,
) -> SafetyCheckResult:
    """Run layered safety screening and enforce persistent crisis-state follow-up."""
    history = recent_history or []

    local_flagged = detect_local_crisis(message)
    llm_flagged = False
    if not local_flagged and not prior_crisis_active and client is not None and needs_llm_safety_triage(message):
        llm_flagged = await check_crisis_with_llm(
            message=message,
            recent_history=history,
            client=client,
            model=model,
        )

    if local_flagged or llm_flagged:
        if client is not None:
            response_text = await generate_ai_safety_response(
                message=message,
                recent_history=history,
                client=client,
                model=model,
                language=language,
                user_name=user_name,
                is_followup_hold=False,
            )
        else:
            response_text = build_crisis_response(language=language, user_name=user_name)

        return SafetyCheckResult(
            is_crisis=True,
            crisis_active=True,
            source="local_pattern" if local_flagged else "llm_triage",
            reason="Detected suicidal intent, self-harm, or immediate danger.",
            response_text=response_text,
        )

    if prior_crisis_active:
        if has_explicit_safety_confirmation(message):
            return SafetyCheckResult(
                is_crisis=False,
                crisis_active=False,
                source="safety_confirmed",
                reason="User explicitly confirmed current safety/support.",
            )

        if client is not None:
            response_text = await generate_ai_safety_response(
                message=message,
                recent_history=history,
                client=client,
                model=model,
                language=language,
                user_name=user_name,
                is_followup_hold=True,
            )
        else:
            response_text = build_crisis_followup_response(language=language, user_name=user_name)

        return SafetyCheckResult(
            is_crisis=True,
            crisis_active=True,
            source="crisis_followup_hold",
            reason="Maintaining safety follow-up until immediate risk is addressed.",
            response_text=response_text,
        )

    return SafetyCheckResult(
        is_crisis=False,
        crisis_active=False,
        source="clear",
    )
