"""
Parsing utilities for RLM trjaectories.
"""

import json
import re

from rlm.core.types import REPLResult, RLMIteration


def find_code_blocks(text: str) -> list[str]:
    """
    Find REPL code blocks in text wrapped in triple backticks and return List of content(s).
    Returns None if no code blocks are found.
    """
    pattern = r"```repl\s*\n(.*?)\n```"
    results = []

    for match in re.finditer(pattern, text, re.DOTALL):
        code_content = match.group(1).strip()
        results.append(code_content)

    return results


def _truncate_result(result: REPLResult, max_character_length: int) -> str:
    text = format_execution_result(result)
    if len(text) > max_character_length:
        text = text[:max_character_length] + f"... + [{len(text) - max_character_length} chars...]"
    return text


def format_iteration(
    iteration: RLMIteration, max_character_length: int = 20000
) -> list[dict[str, str]]:
    """
    Format an RLM iteration into message-history entries for the next turn.

    Tool-call transport (default): the assistant message carries the model's
    ``tool_calls`` verbatim, followed by one ``tool`` message per call whose
    ``tool_call_id`` matches — the wire-faithful OpenAI shape. Every tool call
    the model made gets a response (a ``repl`` call gets its execution output;
    any other/unknown tool gets an error stub) so the next request is valid.

    Legacy ```repl```-fence path (no ``tool_calls`` on the iteration, e.g. the
    training env): falls back to the old assistant-then-user shape, with one
    combined user message holding the concatenated REPL outputs.

    Args:
        iteration: The iteration to format.
        max_character_length: Per-block cap on the formatted execution result.

    Returns:
        The list of messages to append to the next prompt.
    """
    tool_calls = iteration.tool_calls or []

    if tool_calls:
        assistant_msg: dict = {"role": "assistant", "content": iteration.response or None}
        assistant_msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    # Re-serialize from the parsed args so the replayed arguments
                    # are always valid JSON, even when the model's original string
                    # had unescaped control chars (some servers 400 on those).
                    # The server re-parses this field anyway, so exact byte
                    # fidelity to the model's emission is unnecessary.
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments),
                },
            }
            for tc in tool_calls
        ]
        messages: list[dict] = [assistant_msg]

        # Map executed results back to their originating tool-call id.
        result_by_id = {
            cb.tool_call_id: _truncate_result(cb.result, max_character_length)
            for cb in iteration.code_blocks
        }
        invalid_by_id = iteration.invalid_tool_results or {}
        for tc in tool_calls:
            content = result_by_id.get(tc.id)
            if content is None:
                content = invalid_by_id.get(
                    tc.id, f"Error: tool '{tc.name}' is not available."
                )
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": content})
        return messages

    # Legacy fence path: assistant text + one combined user reply.
    messages = [{"role": "assistant", "content": iteration.response}]
    parts = []
    multi = len(iteration.code_blocks) > 1
    for i, code_block in enumerate(iteration.code_blocks):
        result = _truncate_result(code_block.result, max_character_length)
        header = f"REPL output (block {i + 1}):" if multi else "REPL output:"
        parts.append(f"{header}\n{result}")

    if parts:
        messages.append({"role": "user", "content": "\n\n".join(parts)})
    return messages


################
# TODO: Remove and refactor these soon
################


def format_execution_result(result: REPLResult) -> str:
    """
    Format the execution result as a string for display.

    Args:
        result: The REPLResult object to format.
    """
    result_parts = []

    if result.stdout:
        result_parts.append(f"\n{result.stdout}")

    if result.stderr:
        result_parts.append(f"\n{result.stderr}")

    # Show some key variables (excluding internal ones)
    important_vars = {}
    for key, value in result.locals.items():
        if not key.startswith("_") and key not in [
            "__builtins__",
            "__name__",
            "__doc__",
        ]:
            # Only show simple types or short representations
            if isinstance(value, (str, int, float, bool, list, dict, tuple)):
                important_vars[key] = ""

    if important_vars:
        result_parts.append(f"REPL variables: {list(important_vars.keys())}\n")

    return "\n\n".join(result_parts) if result_parts else "No output"


def convert_context_for_repl(context):
    """
    Convert REPL context to either some
    """
    if isinstance(context, dict):
        context_data = context
        context_str = None
    elif isinstance(context, str):
        context_data = None
        context_str = context
    elif isinstance(context, list):
        if len(context) > 0 and isinstance(context[0], dict):
            if "content" in context[0]:
                context_data = [msg.get("content", "") for msg in context]
            else:
                context_data = context
            context_str = None
        else:
            context_data = context
            context_str = None
    else:
        context_data = context
        context_str = None

    return context_data, context_str
