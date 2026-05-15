from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from dataclasses import dataclass, field
from typing import Any

from .agent import AgentEngine
from .brain import BrainError, OllamaBrain
from .config import AppConfig
from .consolidation import MemoryConsolidator
from .deterministic_verifier import DeterministicVerifier
from .executor import ExecutionResult, WindowsExecutor
from .intent_router import IntentRouter, RoutedIntent
from .memory import MemoryStore
from .observer import EnvironmentObserver
from .parser import CommandParser, ParserError
from .policy_engine import PolicyEngine
from .planner import TaskPlanner
from .reflection import ReflectionEngine
from .schema import AssistantCommand
from .skills import SkillLibrary
from .speech import FasterWhisperSpeechRecognizer, SpeechError
from .tts import Pyttsx3Speaker
from .verifier import StepVerifier
from .vision import VisionAwareness


EXIT_WORDS = {"exit", "quit", "stop", "goodbye"}
YES_WORDS = {"yes", "y", "confirm", "confirmed", "do it", "proceed"}

STANDARD_LOG_ATTRS = {
    "args",
    "asctime",
    "created",
    "exc_info",
    "exc_text",
    "filename",
    "funcName",
    "levelname",
    "levelno",
    "lineno",
    "module",
    "msecs",
    "message",
    "msg",
    "name",
    "pathname",
    "process",
    "processName",
    "relativeCreated",
    "stack_info",
    "thread",
    "threadName",
}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in STANDARD_LOG_ATTRS and not key.startswith("_"):
                payload[key] = self._safe(value)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=True)

    @classmethod
    def _safe(cls, value: Any) -> Any:
        try:
            json.dumps(value)
            return value
        except TypeError:
            return str(value)


def setup_logging(config: AppConfig, level: str) -> None:
    config.log_dir.mkdir(parents=True, exist_ok=True)
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))

    file_handler = logging.FileHandler(config.log_dir / "jarvis.log", encoding="utf-8")
    file_handler.setFormatter(JsonFormatter())

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(numeric_level)
    root.addHandler(console)
    root.addHandler(file_handler)


@dataclass(slots=True)
class Assistant:
    config: AppConfig
    brain: OllamaBrain
    parser: CommandParser
    executor: WindowsExecutor
    speaker: Pyttsx3Speaker
    memory: MemoryStore
    router: IntentRouter
    agent: AgentEngine | None = None
    input_mode: str = "text"
    active_mode: str = "assistant"
    recognizer: FasterWhisperSpeechRecognizer | None = None
    history: list[dict[str, str]] = field(default_factory=list)
    _tts_tasks: set[asyncio.Task[None]] = field(default_factory=set, init=False, repr=False)

    def run(self, once: bool = False, initial_command: str | None = None) -> int:
        return asyncio.run(self.run_async(once=once, initial_command=initial_command))

    async def run_async(self, once: bool = False, initial_command: str | None = None) -> int:
        print(
            f"{self.config.assistant_name} is ready "
            f"({self.input_mode} input, {self.active_mode} mode). Type 'exit' to stop."
        )
        if self.config.dry_run:
            print("Dry-run mode is ON. System-changing actions will be described, not performed.")

        try:
            while True:
                user_text = initial_command if initial_command is not None else await self._read_input()
                initial_command = None
                if not user_text:
                    if once:
                        return 0
                    continue
                if user_text.strip().lower() in EXIT_WORDS:
                    return 0

                response = await self.handle_text(user_text)
                print(f"{self.config.assistant_name}: {response}")
                self._speak_background(response)

                if once:
                    await self._drain_speech_tasks(timeout=1.5)
                    return 0
        finally:
            await self._drain_speech_tasks(timeout=1.0)

    async def handle_text(self, user_text: str) -> str:
        logger = logging.getLogger(__name__)
        logger.info(
            "User input received",
            extra={"event": "input.user", "user_text": user_text, "mode": self.active_mode},
        )

        if self._is_agent_switch(user_text):
            self.active_mode = "agent"
            return "Switched to agent mode."
        if self._is_assistant_switch(user_text):
            self.active_mode = "assistant"
            return "Switched to assistant mode."
        if self.active_mode == "agent":
            return await self._handle_agent_goal(user_text)

        routed = await asyncio.to_thread(
            self.router.route,
            user_text,
            current_mode=self.active_mode,
            memory=self.memory,
        )
        self.active_mode = routed.mode
        logger.info(
            "Intent routing complete",
            extra={
                "event": "router.result",
                "source": routed.source,
                "reason": routed.reason,
                "mode": routed.mode,
                "used_llm": routed.use_llm,
            },
        )

        command: AssistantCommand | None = None
        result: ExecutionResult
        try:
            command = routed.command or await self._command_from_llm(user_text, routed)
            logger.info(
                "Structured command ready",
                extra={"event": "command.parsed", "command": command.safe_dump(), "source": routed.source},
            )
            if not await self._confirm_if_needed(command):
                result = ExecutionResult(False, "Cancelled. I did not perform the action.")
            else:
                result = await self._execute_command(command)
                if result.needs_confirmation and await self._confirm_if_needed(command, result.message):
                    command.confirmed = True
                    result = await self._execute_command(command)
                if self._should_self_debug(result):
                    result = await self._self_debug_retry(user_text, command, result)
        except BrainError as exc:
            logger.warning("Brain failed", extra={"event": "llm.error", "error": str(exc)})
            result = ExecutionResult(False, str(exc))
        except ParserError as exc:
            logger.warning("Parser rejected LLM output", extra={"event": "parser.error", "error": str(exc)})
            result = ExecutionResult(
                False,
                "I could not convert that into a safe structured action. Please rephrase.",
            )
        except Exception as exc:
            logger.exception("Unexpected assistant failure", extra={"event": "assistant.error"})
            result = ExecutionResult(False, f"I hit an unexpected error: {exc}")

        await asyncio.to_thread(
            self.memory.record_command,
            user_text=user_text,
            mode=self.active_mode,
            source=routed.source,
            command=command,
            result_ok=result.ok,
            result_message=result.message,
        )
        self._remember(user_text, result.message)
        return result.message

    async def _handle_agent_goal(self, user_text: str) -> str:
        if self.agent is None:
            return "Agent mode is not initialized."
        logger = logging.getLogger(__name__)
        try:
            run = await self.agent.run_goal(user_text)
            logger.info(
                "Agent goal result",
                extra={
                    "event": "agent.goal.result",
                    "ok": run.ok,
                    "task_id": run.task_id,
                    "steps_run": run.steps_run,
                    "final_response": run.final_response,
                },
            )
            await asyncio.to_thread(
                self.memory.record_command,
                user_text=user_text,
                mode="agent",
                source="agent",
                command=None,
                result_ok=run.ok,
                result_message=run.final_response,
            )
            self._remember(user_text, run.final_response)
            return run.final_response
        except BrainError as exc:
            logger.warning("Agent planner failed", extra={"event": "agent.goal.error", "error": str(exc)})
            return str(exc)
        except Exception as exc:
            logger.exception("Agent mode failed", extra={"event": "agent.goal.crash"})
            return f"Agent mode failed: {exc}"

    async def _command_from_llm(self, user_text: str, routed: RoutedIntent) -> AssistantCommand:
        logger = logging.getLogger(__name__)
        memory_context = await asyncio.to_thread(self.memory.context_for_prompt)
        raw_plan = await asyncio.to_thread(
            self.brain.plan,
            user_text,
            self.history,
            memory_context,
            routed.mode,
        )
        logger.info(
            "LLM response received",
            extra={"event": "llm.response", "raw_response": raw_plan[:4000], "mode": routed.mode},
        )

        def repair_callback(bad_output: str, error: ParserError, _attempt: int) -> str:
            repaired = self.brain.repair_json(
                user_text=user_text,
                bad_output=bad_output,
                parser_error=str(error),
                memory_context=memory_context,
                active_mode=routed.mode,
            )
            logger.info(
                "LLM JSON repair response received",
                extra={"event": "llm.repair_response", "raw_response": repaired[:4000]},
            )
            return repaired

        return await asyncio.to_thread(self.parser.parse_with_recovery, raw_plan, repair_callback)

    async def _execute_command(self, command: AssistantCommand) -> ExecutionResult:
        result = await asyncio.to_thread(self.executor.execute, command)
        logging.getLogger(__name__).info(
            "Execution result",
            extra={
                "event": "executor.result",
                "ok": result.ok,
                "needs_confirmation": result.needs_confirmation,
                "result_message": result.message,
                "data": result.data,
            },
        )
        return result

    async def _confirm_if_needed(
        self,
        command: AssistantCommand,
        custom_message: str | None = None,
    ) -> bool:
        if not command.requires_confirmation or command.confirmed:
            return True
        prompt = custom_message or f"Please confirm this action: {command.public_summary()}"
        full_prompt = f"{prompt}. Say or type 'yes' to proceed."
        print(f"{self.config.assistant_name}: {full_prompt}")
        self._speak_background(full_prompt)
        answer = (await self._read_input(confirming=True)).strip().lower()
        confirmed = answer in YES_WORDS
        if confirmed:
            command.confirmed = True
        logging.getLogger(__name__).info(
            "Confirmation response",
            extra={"event": "confirmation.response", "confirmed": confirmed, "command": command.safe_dump()},
        )
        return confirmed

    async def _confirm_agent_action(self, prompt: str) -> bool:
        full_prompt = f"{prompt}. Say or type 'yes' to proceed."
        print(f"{self.config.assistant_name}: {full_prompt}")
        self._speak_background(full_prompt)
        answer = (await self._read_input(confirming=True)).strip().lower()
        confirmed = answer in YES_WORDS
        logging.getLogger(__name__).info(
            "Agent confirmation response",
            extra={"event": "agent.confirmation", "confirmed": confirmed, "prompt": prompt},
        )
        return confirmed

    def _should_self_debug(self, result: ExecutionResult) -> bool:
        return self.config.self_debug_enabled and not result.ok and not result.needs_confirmation

    async def _self_debug_retry(
        self,
        user_text: str,
        failed_command: AssistantCommand,
        failed_result: ExecutionResult,
    ) -> ExecutionResult:
        logger = logging.getLogger(__name__)
        logger.info(
            "Starting self-debug retry",
            extra={
                "event": "self_debug.start",
                "failed_command": failed_command.safe_dump(),
                "error": failed_result.message,
            },
        )
        try:
            memory_context = await asyncio.to_thread(self.memory.context_for_prompt)
            raw_plan = await asyncio.to_thread(
                self.brain.repair_execution,
                user_text=user_text,
                failed_command=failed_command.safe_dump(),
                error_message=failed_result.message,
                memory_context=memory_context,
                active_mode=self.active_mode,
            )
            logger.info(
                "Self-debug LLM response",
                extra={"event": "self_debug.llm_response", "raw_response": raw_plan[:4000]},
            )

            def repair_callback(bad_output: str, error: ParserError, _attempt: int) -> str:
                return self.brain.repair_json(
                    user_text=user_text,
                    bad_output=bad_output,
                    parser_error=str(error),
                    memory_context=memory_context,
                    active_mode=self.active_mode,
                )

            corrected = await asyncio.to_thread(
                self.parser.parse_with_recovery,
                raw_plan,
                repair_callback,
            )
            logger.info(
                "Self-debug corrected command",
                extra={"event": "self_debug.corrected", "command": corrected.safe_dump()},
            )
            if not await self._confirm_if_needed(corrected):
                return ExecutionResult(False, "Cancelled corrected retry. I did not perform the action.")
            retry_result = await self._execute_command(corrected)
            if retry_result.ok:
                return retry_result
            return ExecutionResult(
                False,
                f"{failed_result.message}\nSelf-debug retry also failed: {retry_result.message}",
                {"retry": retry_result.data},
            )
        except Exception as exc:
            logger.warning("Self-debug retry failed", extra={"event": "self_debug.error", "error": str(exc)})
            return failed_result

    async def _read_input(self, confirming: bool = False) -> str:
        if self.input_mode == "voice":
            if confirming:
                print("Listening for confirmation...")
            else:
                print(f"Listening for {self.config.stt_record_seconds} seconds...")
            if not self.recognizer:
                raise RuntimeError("Voice mode requires a speech recognizer")
            try:
                text = await asyncio.to_thread(self.recognizer.listen)
                print(f"You: {text}")
                return text
            except SpeechError as exc:
                logging.getLogger(__name__).warning(
                    "Speech input failed",
                    extra={"event": "speech.error", "error": str(exc)},
                )
                print(f"Speech input failed: {exc}")
                return ""
        prompt = "Confirm> " if confirming else "You> "
        try:
            return (await asyncio.to_thread(input, prompt)).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return "exit"

    def _speak_background(self, text: str) -> None:
        if not self.config.tts_enabled or not text.strip():
            return
        task = asyncio.create_task(asyncio.to_thread(self.speaker.speak, text))
        self._tts_tasks.add(task)

        def done_callback(done: asyncio.Task[None]) -> None:
            self._tts_tasks.discard(done)
            try:
                done.result()
            except asyncio.CancelledError:
                pass
            except Exception:
                logging.getLogger(__name__).exception(
                    "Background TTS failed",
                    extra={"event": "tts.error"},
                )

        task.add_done_callback(done_callback)

    async def _drain_speech_tasks(self, timeout: float) -> None:
        if not self._tts_tasks:
            return
        done, pending = await asyncio.wait(self._tts_tasks, timeout=timeout)
        for task in done:
            try:
                task.result()
            except Exception:
                logging.getLogger(__name__).debug("TTS task ended with error", exc_info=True)
        for task in pending:
            task.cancel()

    def _remember(self, user_text: str, assistant_text: str) -> None:
        self.history.extend(
            [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": assistant_text[:1000]},
            ]
        )
        del self.history[:-8]

    @staticmethod
    def _is_agent_switch(user_text: str) -> bool:
        normalized = " ".join(user_text.strip().lower().split())
        return normalized in {
            "agent mode",
            "switch to agent mode",
            "go to agent mode",
            "enable agent mode",
        }

    @staticmethod
    def _is_assistant_switch(user_text: str) -> bool:
        normalized = " ".join(user_text.strip().lower().split())
        return normalized in {
            "assistant mode",
            "switch to assistant mode",
            "go to assistant mode",
            "disable agent mode",
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the local Jarvis assistant.")
    parser.add_argument(
        "--mode",
        choices=["text", "voice", "agent"],
        default="text",
        help="'text' and 'voice' select input mode; 'agent' starts text input in agent mode.",
    )
    parser.add_argument("--assistant-mode", choices=["assistant", "coder", "agent"], default="assistant")
    parser.add_argument("--once", action="store_true", help="Handle one command and exit.")
    parser.add_argument("--command", help="Command text for --once or scripted use.")
    parser.add_argument("--dry-run", action="store_true", help="Describe actions without changing the system.")
    parser.add_argument("--no-tts", action="store_true", help="Disable voice output.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    config = AppConfig.from_env()
    if args.dry_run:
        config.dry_run = True
    if args.no_tts:
        config.tts_enabled = False
    setup_logging(config, args.log_level)

    input_mode = "text" if args.mode == "agent" else args.mode
    active_mode = "agent" if args.mode == "agent" else args.assistant_mode

    recognizer = FasterWhisperSpeechRecognizer(config) if input_mode == "voice" else None
    brain = OllamaBrain(config)
    parser = CommandParser(max_retries=config.parser_retries)
    executor = WindowsExecutor(config)
    speaker = Pyttsx3Speaker(config)
    memory = MemoryStore(config.memory_db_path)
    router = IntentRouter()
    planner = TaskPlanner(
        brain=brain,
        max_steps=config.agent_max_steps,
        retries=config.agent_planner_retries,
    )
    verifier = StepVerifier(brain=brain, retries=config.verifier_retries)
    assistant = Assistant(
        config=config,
        brain=brain,
        parser=parser,
        executor=executor,
        speaker=speaker,
        memory=memory,
        router=router,
        input_mode=input_mode,
        active_mode=active_mode,
        recognizer=recognizer,
    )
    assistant.agent = AgentEngine(
        config=config,
        planner=planner,
        executor=executor,
        memory=memory,
        confirm_callback=assistant._confirm_agent_action,
        verifier=verifier,
        deterministic_verifier=DeterministicVerifier(),
        observer=EnvironmentObserver(),
        reflection_engine=ReflectionEngine(brain=brain),
        skill_library=SkillLibrary(),
        policy_engine=PolicyEngine(),
        vision=VisionAwareness(),
        consolidator=MemoryConsolidator(memory),
    )
    return assistant.run(once=args.once or bool(args.command), initial_command=args.command)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
