# MindCare — AI Mental Wellbeing Chatbot

**MindCare** is a clean, responsive, multilingual AI mental wellbeing conversation platform built with **HTML, CSS, JavaScript**, **Python + FastAPI**, **SQLite**, and the **OpenAI API**.

> **Wellbeing Notice:** MindCare is an AI wellbeing support tool, not a replacement for professional mental healthcare. It does not diagnose illnesses, prescribe medication, or provide emergency intervention.
>
> **Crisis Support (India):** Call **Tele-MANAS at 14416** (24/7 free helpline) or **112** for emergency services, or visit the nearest hospital.

---

## Key Capabilities

- **Clean, Clutter-Free Chat UI:** MindCare branding, responsive chat history sidebar, clean message bubbles with timestamps & non-clinical emotion tags, typing indicator (`MindCare is thinking...`), `Enter` to send, and `Shift+Enter` for a new line.
- **Real Context-Aware AI Conversations:** Powered by the configured OpenAI model (`AsyncOpenAI`) using full conversation history, remembered context, and direct-question understanding—no hardcoded or template-based normal replies.
- **Automatic First-Message Permanent Language Lock:** Detects language & script on the first meaningful message (supporting English, Tanglish, Tamil, Hindi, Romanized Hindi, Telugu, Malayalam, Kannada, Bengali, Marathi, Spanish, French, Arabic, Chinese, Japanese, and other OpenAI-supported languages), saves `conversation_language` and `script_style` in SQLite, and keeps the conversation in that language until the user explicitly requests a switch.
- **10-Class Non-Clinical Emotion Detection:** Tracks `Neutral`, `Happy`, `Sad`, `Stress`, `Anxiety`, `Anger`, `Fear`, `Loneliness`, `Hopelessness`, and `Crisis concern` independently from language lock.
- **Safety-First Crisis Handling:** Screens direct and indirect suicidal, self-harm, and severe hopelessness cues across languages before normal AI generation, asks about immediate danger, prioritizes trusted human & emergency support (**Tele-MANAS 14416**, **112**), and maintains safety follow-up across `"hi"` / `"okay"` / topic changes.

---

## Setup & Local Execution

1. Activate virtual environment inside `MindCare/backend`:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` in `MindCare/backend/` and configure your OpenAI API key:
   ```env
   OPENAI_API_KEY=your_real_openai_api_key
   OPENAI_MODEL=gpt-4o-mini
   OPENAI_TEMPERATURE=0.65
   OPENAI_MAX_TOKENS=320
   OPENAI_TIMEOUT=20.0
   ```
3. Run the server from the workspace root or `MindCare/backend`:
   ```powershell
   MindCare\backend\.venv\Scripts\python.exe -m uvicorn main:app --app-dir MindCare\backend --host 127.0.0.1 --port 8000
   ```
4. Open **http://127.0.0.1:8000** in your browser.

---

## Automated Tests

```powershell
MindCare\backend\.venv\Scripts\python.exe -m pytest MindCare\backend\test_app.py -v
```
