# Jarvis Local AI Assistant

Jarvis is a local-first Windows AI voice assistant. It uses faster-whisper for speech-to-text, a fast rule-based router for common commands, Ollama for complex local LLM planning, a strict JSON command parser with recovery retries, a guarded Windows executor, SQLite memory, pyttsx3 for background text-to-speech, and a graph-based autonomous agent runtime with deterministic verification, environment observation, reflection, strategy replanning, reusable skills, policy learning, and compressed planning context.

## Project Structure

```text
JARVIS/
  jarvis/
    speech.py      # faster-whisper microphone transcription
    brain.py       # local Ollama reasoning/planning
    intent_router.py # fast rule-based routing before Ollama
    planner.py     # LLM execution graph planning and replanning
    agent.py       # graph scheduler and supervised agent loop
    execution_graph.py # DAG schema, validation, and ready-node scheduling
    deterministic_verifier.py # file/process/window/result checks before LLM verification
    verifier.py    # semantic LLM step verification fallback
    observer.py    # cached Windows environment snapshots
    reflection.py  # post-run reflection and lessons
    skills.py      # reusable workflow learning and retrieval
    policy_engine.py # lightweight policy from tool/cost history
    consolidation.py # memory summarization and cognitive compression
    vision.py      # lightweight window/screenshot/OCR awareness
    parser.py      # JSON extraction and schema validation
    memory.py      # SQLite app/command/preference memory
    schema.py      # allowed intents and safety rules
    executor.py    # Windows actions with allowlists and confirmations
    sandbox.py     # best-effort Python code sandbox
    tts.py         # pyttsx3 voice output
    config.py      # env-driven configuration
    main.py        # agent loop
  tests/
  scripts/run.ps1
  run_assistant.py
  requirements.txt
  jarvis.log
  jarvis_memory.sqlite3
  jarvis_sandbox/
```

## Hardware Profile

Defaults are tuned for a 16GB RAM laptop with an NVIDIA RTX 2050 4GB VRAM:

- Ollama model: `mistral:7b-instruct-q4_K_M`
- LLM context: `2048` tokens
- STT: `base.en` on CPU with `int8`
- Optional STT CUDA mode: `int8_float16`

## Setup

1. Install Python 3.11 or newer.
2. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

3. Install Ollama for Windows, then pull a quantized 7B model:

```powershell
ollama pull mistral:7b-instruct-q4_K_M
```

If that tag is unavailable in your Ollama install, use another 7B/8B Q4 model and set:

```powershell
$env:JARVIS_OLLAMA_MODEL="llama3.1:8b-instruct-q4_K_M"
```

4. Optional configuration:

```powershell
Copy-Item .env.example .env
```

The app reads environment variables directly. PowerShell can set them with `$env:NAME="value"`.

## Run

Text mode:

```powershell
python -m jarvis.main --mode text
```

Voice mode:

```powershell
python -m jarvis.main --mode voice
```

Safe dry-run mode:

```powershell
python -m jarvis.main --mode text --dry-run --no-tts
```

Start in coder mode:

```powershell
python -m jarvis.main --mode text --assistant-mode coder
```

Start in agent mode:

```powershell
python -m jarvis.main --mode agent
```

PowerShell helper:

```powershell
.\scripts\run.ps1 -Mode text -DryRun -NoTts
```

## Example Commands

- "Open notepad"
- "Close notepad"
- "Switch to coder mode"
- "Switch to agent mode"
- "Find a CSV dataset online and plot it"
- "Search for report.pdf in my Documents folder"
- "Copy C:\\Users\\me\\Documents\\notes.txt to C:\\Users\\me\\Desktop"
- "Delete C:\\Users\\me\\Desktop\\old.txt"  
  Jarvis will ask for confirmation before deleting.
- "Set volume to 35 percent"
- "Search the web for Python pathlib examples"
- "Generate a Python function that validates an email address"
- "Run this Python code: print(sum(range(10)))"  
  Jarvis will ask for confirmation, then run it in the sandbox.
- "Shutdown the computer"  
  Jarvis will ask for confirmation.

## Safety Model

- LLM output is never executed as text.
- Simple commands are handled by deterministic routing before the LLM.
- Agent mode creates validated execution graphs, schedules dependency-ready nodes, verifies results deterministically first, updates world state, and replans after failures.
- Proven safe skills can be reused before LLM planning; sensitive skills are supplied as planner hints instead of blindly replayed.
- Policy learning deprioritizes unreliable or slow tools and prefers deterministic/low-cost actions.
- Memory consolidation compresses old runtime events and reflections so prompts stay short.
- The LLM must return one JSON object.
- The parser extracts messy JSON and can request up to three local LLM JSON repair attempts.
- Pydantic validates intent-specific fields.
- Dangerous actions require a human confirmation that the LLM cannot set.
- Known apps use `APP_MAP` in `executor.py`; unknown safe names use the Windows `start` fallback.
- File operations are restricted to configured allowed roots.
- Generated Python runs only through the local sandbox with AST checks, restricted builtins, an isolated temp directory, no shell, and a timeout.
- Failed executions can be sent back to the local LLM once for a corrected structured JSON retry.
- Structured runtime events are written to `jarvis.log` and SQLite; persistent memory is stored in `jarvis_memory.sqlite3`.

## Agent Runtime

Agent mode runs this bounded graph loop:

1. Understand the user goal.
2. Capture a cached environment snapshot and update world state.
3. Retrieve matching skills, derive a policy, and compress memory/world state.
4. Reuse a safe direct skill if confidence is high enough; otherwise ask the local LLM for a hierarchical execution graph.
5. Validate the graph for missing nodes, bad dependencies, and cycles.
6. Run dependency-ready safe nodes in parallel, bounded by `JARVIS_AGENT_MAX_PARALLEL`.
7. Verify each result with deterministic checks first, then semantic LLM verification only when needed.
8. Store observations, runtime events, tool reliability, latency, artifacts, and failures in SQLite.
9. Learn successful workflows as reusable skills and consolidate old memory into compact summaries.
10. On failure, replan with `retry_same`, `simplify_task`, `alternative_tool`, then `step_back`.
11. Stop at `JARVIS_AGENT_MAX_STEPS`, `JARVIS_AGENT_MAX_REPLANS`, or repeated-failure supervisor limits.

Registered tools include `open_app`, `close_app`, `run_code`, `search_file`, `web_search`, `download_file`, `file_copy`, `file_move`, `file_delete`, `volume_control`, `system_control`, and `respond`.

If all replanning strategies fail, Jarvis returns a structured failure message:

```json
{"status":"failed","reason":"...","attempts":3}
```

Example execution graph:

```json
{
  "goal": "Find a CSV dataset online and plot it",
  "subgoals": ["find dataset", "download dataset", "plot dataset"],
  "nodes": [
    {"id": "find_dataset", "tool": "web_search", "input": {"query": "small CSV dataset"}},
    {"id": "download_dataset", "tool": "download_file", "input": {"url": "https://example.com/data.csv"}},
    {"id": "plot_dataset", "tool": "run_code", "input": {"language": "python", "code": "print('plot')"}}
  ],
  "edges": [["find_dataset", "download_dataset"], ["download_dataset", "plot_dataset"]]
}
```

Example runtime event:

```json
{"timestamp":"2026-05-07T12:00:00Z","event":"tool_executed","tool":"run_code","status":"success"}
```

Example reflection:

```json
{"successes":["download_file succeeded"],"failures":[],"lessons":["Prefer tools and inputs that passed deterministic verification."]}
```

Example learned skill:

```json
{
  "skill_name": "csv_plot_web_search_download_file_run_code",
  "signature": "web_search->download_file->run_code",
  "success_rate": 0.92,
  "metadata": {"direct_reusable": false, "tools": ["web_search", "download_file", "run_code"]}
}
```

Example policy:

```json
{
  "task_complexity": "low",
  "prefer_skill_reuse": true,
  "avoid_llm_planning": true,
  "deprioritized_tools": ["download_file"]
}
```

Example consolidation:

```json
{"kind":"tools","summary":"download_file: success_rate=0.88; run_code: success_rate=0.78","confidence":0.9}
```

Lightweight vision uses window titles and UI hints by default. Screenshot OCR is local and optional through Pillow plus pytesseract/Tesseract; if OCR is unavailable, Jarvis degrades to window-title awareness without blocking execution.

## Tests

```powershell
pytest
```

The tests cover parser validation, confirmation enforcement, file search, dry-run app execution, sandbox blocking, execution graph validation, deterministic verification, observer and vision snapshots, reflection, skill learning, policy learning, memory consolidation, cost tracking, and parallel graph scheduling.
