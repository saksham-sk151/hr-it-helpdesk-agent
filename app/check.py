"""Check every connection, one at a time.

python -m app.check         everything except voice
python -m app.check voice   voice only: speak a sentence, then transcribe it (no Gemini requests)
"""

import asyncio
import sys

from app import config


def check_gemini(model: str) -> str:
    from app.graph import gemini, text_of

    return text_of(gemini(model).invoke("Reply with the single word: ready")).strip()


def check_policies() -> str:
    from app.ingest import PolicyStore

    hits = PolicyStore.connect().search("How many annual leave days do we get?")
    return hits[0].source if hits else "no match, run: python -m app.ingest --scores"


def check_mcp() -> str:
    from app.tools import load_sql_tool

    async def run():
        tool = await load_sql_tool(attempts=1)
        return await tool.ainvoke(
            {"sql": "SELECT remaining_days FROM employee_leave_view WHERE employee_id = 'E102' AND leave_type = 'annual'"}
        )

    return str(asyncio.run(run()))[:200]


def check_voice() -> str:
    from app import voice

    heard = voice.transcribe(voice.synthesise("How many leave days does E102 have left?"))
    if "leave" not in heard.lower():
        raise RuntimeError(f"Heard: {heard!r}")
    return f"heard {heard!r}"


def main() -> None:
    failed = False
    voice_only = {"Voice (Piper to Whisper)": check_voice}
    connections = {
        f"Gemini agent model ({config.LLM_MODEL})": lambda: check_gemini(config.LLM_MODEL),
        f"Gemini guard model ({config.GUARD_MODEL})": lambda: check_gemini(config.GUARD_MODEL),
        "Policy search (Qdrant)": check_policies,
        "Employee data (Postgres via MCP)": check_mcp,
    }
    for name, check in (voice_only if "voice" in sys.argv[1:] else connections).items():
        try:
            print(f"OK    {name}: {check()}")
        except Exception as error:
            failed = True
            print(f"FAIL  {name}: {type(error).__name__}: {str(error)[:300]}")
    sys.exit(failed)


if __name__ == "__main__":
    main()
