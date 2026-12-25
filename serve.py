# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ledger-verify: plan -> work (evidence ledger) -> independent verify -> fix.

Derived from Google's custom-openai sample submission (Apache-2.0, see
LICENSE); the streaming/compaction/retry/MCP machinery below is upstream,
the three-phase orchestration, role prompts, time/cost budgeting and
read-only phase gating are this entry's modifications (MIT).

Tool-calling harness for any OpenAI-compatible model endpoint.

Connects to `MODEL_BASE_URL` using `MODEL_API_KEY` and `MODEL_NAME`. The model
works in the task container through four built-in tools (`bash`, `read_file`,
`write_file`, `edit_file`) plus the task's own MCP tools, and finishes when it
provides a complete answer without calling a tool. That answer becomes the final
message. Calls go to the Chat Completions API, or to the Responses API for
OpenAI's GPT-6 models (`RESPONSES_MODELS`).

Optional environment variables: `MAX_OUTPUT_TOKENS` (default `32000`),
`COMPACT_AT_TOKENS` (default `150000`), and `REASONING_EFFORT` (default `max`
for Claude, GLM, GPT-6 and DeepSeek-V4, `high` for other models).
"""

from __future__ import annotations

import asyncio
import json
import os
import posixpath
import random
import re
import shlex
import sys
import time
import types
from typing import Any

import openai
import taskbridge

MODEL = os.environ.get("MODEL_NAME", "")
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
# OpenAI's GPT-6 models only support function tools combined with
# reasoning_effort on the Responses API. Other models also switch to
# /v1/responses if /v1/chat/completions returns a 400 directing them there.
RESPONSES_MODELS = ("gpt-6",)
RESPONSES_ONLY = re.compile(
    r"/v1/responses|not supported.{0,80} in /v1/chat/completions"
)
# Claude reuses a cached prompt prefix only where a request marks one
# (marked()); other models cache on their own.
CACHE_MARK = "claude" in MODEL.lower()
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "150000"))
TOOL_RESULT_CHARS = 30_000
# MCP tools are offered as functions up to this many characters of JSON in all
DIRECT_MCP_CHARS = 40_000
# functions one request may offer (OpenAI's limit), the built-in four included
MAX_TOOLS = 128
KEEP_RECENT_RESULTS = 12
FINISH_MARGIN_SEC = 180
# --- ledger-verify phase budgeting (shares of the task's total time) ---
# Planner wraps up once 5% is used (run #10: a 14.7k-char plan, then a worker
# that kept re-reading sources and produced nothing). Reserve ladder (run #20:
# verifier round 2 left the fix phase only 180s, so caught hard-constraint
# failures were never corrected): worker stops with 30% left, verifier 1
# with 22%, fix 1 with 15%, verifier 2 with 8% -- the final fix always
# starts with at least 8% of total time, never just the wrap margin.
# Elapsed caps in solve() additionally stop a phase that started early from
# burning the whole window (cost Pareto: unused time is not spent just
# because it exists).
PLAN_STOP_SHARE = 0.95    # stop planning when this share remains
WORK_STOP_SHARE = 0.30    # stop working when this share remains
VERIFY_STOP_SHARE = 0.22  # verifier round 1 stops when this share remains
FIX1_STOP_SHARE = 0.15    # fix round 1 stops when this share remains
VERIFY2_STOP_SHARE = 0.08 # verifier round 2 stops; final fix keeps this
MAX_FIX_ROUNDS = 2
# Times solve() sends the worker back when its deliverables do not exist yet.
# Prompt-only "skeleton first" failed on run #10, so existence is checked by
# the harness itself, not trusted to the model.
MAX_DELIVERABLE_NUDGES = 3
LEDGER_DIR = ".ledger-verify"
LEDGER_PATH = LEDGER_DIR + "/evidence-ledger.md"
PLAN_PATH = LEDGER_DIR + "/plan.md"
BUILTIN_TOOLS = frozenset({"bash", "read_file", "write_file", "edit_file"})
# Generic read-only gate for MCP tools in planner/verifier phases: a tool
# whose name contains a mutating verb is refused. Name-based only; it never
# branches on which task is running.
MUTATING_MCP = re.compile(
    r"(^|[_\-])(create|update|delete|remove|send|post|put|patch|write|edit|"
    r"insert|upload|submit|approve|reject|close|open|move|rename|set|add|"
    r"assign|invite|pay|order|cancel)([_\-]|$)", re.I)
RETRY_WAITS = (5, 15, 30, 60, 60, 60, 60, 60, 120, 120)
# --- token-cap hardening (spec: writeup/token-cap-spec.md) ---
# Hard cumulative caps per task, env-configurable. Defaults ON so Stage 2
# host runs inherit them; paid/smoke runs set PLE_INPUT_TOKEN_CAP=1000000.
# Input counts gross prompt tokens (cache_read reported separately, still
# counted) for billing safety. Phase shares cap planner/worker/verifier/fix
# at 5/60/15/20% of the input cap. Fix is NOT exempt: solar runs #51/#56
# burned ~353k fix tokens past the 20% share, hit the global cap inside
# fix, and packaged no deliverable (0.0). Fix also stops at 90% of the
# global cap, reserving the last 10% so packaging/gate always run.
DEFAULT_INPUT_TOKEN_CAP = 1_500_000
DEFAULT_OUTPUT_TOKEN_CAP = 250_000
DEFAULT_MAX_MODEL_CALLS = 220
DEFAULT_MAX_RETRIES_PER_CALL = 4
# Worker capped at 45%: runs #57-59 worker burned ~60% reading sources,
# deliverable nudges then had no budget and verifier/fix burned the rest
# with nothing to grade. 15% is reserved for the packaging gate (B2),
# which runs BEFORE verifier/fix and cannot be spent by the worker.
DEFAULT_PHASE_INPUT_SHARES = {"planner": 0.05, "worker": 0.45,
                              "packaging": 0.15, "verifier": 0.15,
                              "fix": 0.20}
TOKEN_LOG_PATH = LEDGER_DIR + "/token-log.jsonl"


def _env_int(name: str, default: int) -> int:
  try:
    return max(0, int(os.environ.get(name, "") or default))
  except ValueError:
    return default


def _phase_input_shares() -> dict[str, float]:
  shares = dict(DEFAULT_PHASE_INPUT_SHARES)
  for part in os.environ.get("PLE_PHASE_INPUT_SHARES", "").split(","):
    if ":" in part:
      name, _, value = part.partition(":")
      try:
        shares[name.strip()] = min(1.0, max(0.0, float(value)))
      except ValueError:
        pass
  return shares
# How endpoints word an error saying the conversation no longer fits (xAI's:
# "maximum prompt length is N but the request contains M tokens"). OpenAI's
# error for too many tools ("'tools': array too long") does not match.
CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many"
    r" tokens|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|too large|exceed)"
    r"|request too large|tokens per minute"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
# The context window and the prompt's share of it, as vLLM, OpenAI, Anthropic,
# Gemini and xAI word them in such an error.
WINDOW_RE = re.compile(
    r"maximum context length (?:is |of )?(\d+)"
    r"|context (?:window|length|size)(?: limit)?(?: is| of)? (\d+)"
    r"|tokens? > (\d+) maximum|maximum number of tokens allowed \((\d+)\)"
    r"|maximum prompt length is (\d+)",
    re.I,
)
PROMPT_RE = re.compile(
    r"(\d+) input tokens|(\d+) in the messages|prompt is too long: (\d+)"
    r"|input token count \((\d+)\)|request contains (\d+) tokens",
    re.I,
)
MIN_OUTPUT = 1024  # the fewest output tokens to ask for
# characters an unread tool result keeps, however full the context
UNREAD_KEEP = 600
# tokens left free in the window, since tokenizers count a little differently
CONTEXT_MARGIN = 1024
# How endpoints word an error refusing a parameter or value outright, unlike one
# that names a smaller maximum.
UNSUPPORTED = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support|not"
    r" (allowed|permitted)"
    r"|extra (inputs|fields)|unexpected",
    re.I,
)
# The standard fields of a streamed tool call, of its function, and of a reply's
# delta. Any other field an endpoint sends goes back with the message: Gemini
# refuses a tool call without its thought signature, which comes in the call's
# extra_content.
CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
    "channel",
}

client = openai.AsyncOpenAI(
    base_url=os.environ.get("MODEL_BASE_URL"),
    api_key=os.environ.get("MODEL_API_KEY") or "none",
    max_retries=0,
    timeout=900,
)

BASE = """You are an expert engineer working on a task in a Linux container. Your tools act inside it: bash (it \
starts in {workdir}), read_file, write_file and edit_file. The container has no internet access.{mcp}
You have about {minutes} minutes for the whole task; time left in your current phase is shown after tool results.
Compute numbers with code, never by mental arithmetic, and carry units through every calculation. Prefer reading \
targeted excerpts (head/tail/grep, sheet/cell ranges) over re-reading whole large files."""

PLANNER = BASE + """

PHASE: RECON + PLAN. You do not produce deliverables. Inspect the task and its files read-only: do not create, \
edit or delete any file, and call task (MCP) tools only to list/read/search/get -- never to create, send, \
update or delete anything. Inventory what actually exists before assuming anything about formats or values.

Reply with a structured plan under exactly these headings:
## Deliverables
One bullet per deliverable, starting with its exact path in backticks, then exact format and what it must \
contain, quoted/paraphrased from the task: - `path/to/file.ext` -- format, contents. The harness parses these \
backticked paths and checks the files exist after the worker phase, so list every graded file and no input \
files here. If the task grades a final message too, say what it must state.
## Source inventory
Every input file/system you found, what it contains, and which deliverable it feeds. Note anything the task \
mentions that you could not find.
## Hard constraints
Every must-pass requirement (safety, feasibility, format, naming, limits) as a checkable statement with its \
source. Breaking one of these is the most expensive failure mode; be exhaustive.
## Method
The engineering method per deliverable: governing equations/standards, order of work, tools/libraries to use, \
and how each key number will be computed in code.
## Verification checks
Concrete checks the worker and an independent verifier can run: file opens/parses, requirement-by-requirement \
coverage, hard-constraint tests, numeric spot-recomputations from sources, cross-file consistency, unit checks.
## Unknowns and assumptions
Anything ambiguous, missing or contradictory, and the assumption to adopt if it cannot be resolved from sources.
Keep the plan specific and checkable; do not pad it."""

WORKER = BASE + """

PHASE: WORK. Execute the plan below, correcting it where the files show it is wrong (note corrections in the \
ledger). Rules:
1. Skeleton first: create every deliverable at its exact path, in its exact format, with real structure and \
   placeholder-free headings, before deep calculation -- a crash or timeout must still leave gradeable files. \
   Then refine in place.
2. Evidence ledger: maintain {ledger} as you work. Every key input number gets a line: value + unit, source \
   (file and page/sheet/cell/section), and where it is used. Flag every assumption as ASSUMPTION with its basis. \
   A number with no source does not go into a deliverable.
3. Hard constraints first: satisfy and explicitly check every hard constraint in the plan before optimising \
   anything (cost, size, elegance). Record each check and its result in the ledger.
4. Recompute, don't transcribe: derive key results with code from ledger inputs; show formula, inputs, units \
   and result in the deliverable where the task expects a calculation trail. Sanity-check magnitudes and units.
5. Produce office/binary formats (docx, xlsx, pdf, ifc, ...) with code so they are real files of that format, \
   then re-open every deliverable and verify it parses and contains what the plan requires. No TODO/TBD/\
   placeholder text anywhere in a deliverable.
6. Keep deliverables internally consistent: the same quantity has the same value and unit in every file and in \
   your final summary.
When done, answer without calling a tool: each deliverable path, the key results with units, hard-constraint \
check outcomes, and any assumption a reviewer must know about. That answer is graded together with your files."""

VERIFIER = BASE + """

PHASE: INDEPENDENT VERIFICATION. You did not do this work and must not trust the summary or the ledger -- \
check the deliverables themselves against the task. Read-only: do not create, edit or delete any file; use \
bash only for inspection (ls, file, unzip -l, python3 to parse/recompute -- no redirects into files, no \
installs); call task (MCP) tools only to list/read/search/get.
Check, in this order:
1. Every deliverable exists at the exact path and in the exact format the task requires, and opens/parses.
2. Every requirement in the task is addressed -- build the requirement list from the task text, not the plan.
3. Every hard constraint (safety/feasibility/format/limit) holds; test it, don't eyeball it.
4. Spot-recompute the key numbers from the original sources (not from the ledger alone), including units; \
   sample ledger entries back to their cited source locations.
5. Internal consistency: same quantity, same value/unit across all files and the summary.
6. No placeholder, TODO, TBD, lorem or unfinished section anywhere; no deliverable contradicts another.
Reply with the single word PASS if everything holds. Otherwise reply with a numbered list of issues only, each \
one specific and fixable: file, location, what is wrong, what the task/source requires, and the correct value \
if you recomputed it. Order hard-constraint failures first. Do not list style preferences."""

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call \
to run it.
{catalog}"""

SUMMARY_PROMPT = """The conversation is getting long, so the earlier turns will be removed. Write notes that let you \
continue without them: what the task requires, what you found in the files, every file you created or changed (with \
its path and state), the numbers and decisions so far, and what remains to do. Be specific."""


def tool(
    name: str, description: str, required: list[str], **properties: Any
) -> dict[str, Any]:
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    required: List of required parameter names.
    **properties: Parameter JSON Schema definitions keyed by parameter name.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command in the task container and return its exit code and"
        " output. Each call starts a new shell in the working directory: only"
        " files persist between calls.",
        ["command"],
        command={"type": "string"},
        timeout_sec={
            "type": "integer",
            "description": (
                "Stop the command after this many seconds (default 120)."
            ),
        },
    ),
    tool(
        "read_file",
        "Read a text file from the task container.",
        ["path"],
        path={"type": "string"},
    ),
    tool(
        "write_file",
        "Create or overwrite a file in the task container; parent directories"
        " are created.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={
            "type": "boolean",
            "description": (
                "Add to the end of the file instead (write a large file in"
                " parts)."
            ),
        },
    ),
    tool(
        "edit_file",
        "Replace exact text in a file. old_text must occur exactly once unless"
        " replace_all is true.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
]
MCP_TOOLS = [
    tool(
        "mcp_find",
        "Show the description and parameters of the task's own tools that match"
        " a query.",
        ["query"],
        query={
            "type": "string",
            "description": "A tool name, or words describing what you need.",
        },
    ),
    tool(
        "mcp_call",
        "Run one of the task's own tools.",
        ["tool", "arguments"],
        tool={"type": "string", "description": "The tool's name as listed."},
        arguments={"type": "object"},
    ),
]


def clip(text: str, limit: int = TOOL_RESULT_CHARS) -> str:
  """Truncates `text` in the middle if it exceeds `limit` characters.

  Args:
    text: String to clip.
    limit: Maximum character length before truncation.

  Returns:
    The original string if within `limit`, or a middle-truncated string.
  """
  if len(text) <= limit:
    return text
  head = limit * 2 // 3
  return (
      f"{text[:head]}\n[... {len(text) - limit} characters cut"
      f" ...]\n{text[-(limit - head):]}"
  )


def parse_arguments(call: dict[str, Any]) -> dict[str, Any] | str:
  """Parses a tool call's arguments into a dict or returns an error string.

  Rewrites `call["arguments"]` as canonical JSON (`"{}"` when invalid) because
  endpoints reject conversations containing malformed tool-call arguments.

  Args:
    call: Tool-call dictionary with an `arguments` JSON string field.

  Returns:
    The parsed arguments dictionary, or an error string for the model.
  """

  def reject(constant):
    raise ValueError(f"{constant} is not valid JSON")

  try:
    args = json.loads(call["arguments"] or "{}", parse_constant=reject)
    if not isinstance(args, dict):
      raise ValueError("the arguments must be a JSON object")
    call["arguments"] = (
        json.dumps(args, ensure_ascii=False)
        .encode("utf-8", "replace")
        .decode("utf-8")
    )
    return args
  except ValueError as exc:
    call["arguments"] = "{}"
    return (
        f"error: the arguments are not a valid JSON object ({exc}); send the"
        " call again"
    )


def unique_name(name: str, taken: Any) -> str:
  """Truncates `name` to 64 chars and appends `_2`, `_3`, ... if in `taken`.

  Args:
    name: Desired function name.
    taken: Collection or mapping of already-used function names.

  Returns:
    A unique function name of at most 64 characters.
  """
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


def visible(text: str) -> str:
  """Strips `<think>...</think>` reasoning blocks from `text`.

  Args:
    text: Assistant response content string.

  Returns:
    The trimmed response text with inline `<think>` blocks removed.
  """
  return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S).strip()


# Provider fields an endpoint sent but then refused when echoed back (learned
# from a 400 naming the property); never send them again in this process.
DROPPED_FIELDS: set[str] = set()


def extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
  """Extracts non-null extra fields from a streamed SDK object `part`.

  The OpenAI SDK stores undeclared provider fields in `part.model_extra`.

  Args:
    part: Streamed Pydantic model object (delta, tool call, or function).
    known: Set of standard field names to exclude.

  Returns:
    Dictionary of extra fields not in `known` whose values are not `None`.
  """
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items()
          if k not in known and k not in DROPPED_FIELDS and v is not None}


def merged(old: Any, new: Any, key: str = "") -> Any:
  """Merges a single delta's extra field value `new` into `old`.

  Merges dictionaries key-by-key, concatenates lists, and replaces scalars.
  Delegates `thinking_blocks` lists to `thinking_blocks()`.

  Args:
    old: Accumulated field value so far.
    new: Incoming delta field value.
    key: Field name being merged.

  Returns:
    The merged field value.
  """
  if key == "thinking_blocks" and isinstance(new, list):
    return thinking_blocks(old if isinstance(old, list) else [], new)
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: merged(old.get(k), v, k) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


def thinking_blocks(
    blocks: list[dict[str, Any]], new: list[Any]
) -> list[dict[str, Any]]:
  """Accumulates streamed Claude `thinking_blocks` deltas.

  Joins consecutive deltas into the current block until a `signature` closes it;
  redacted blocks (containing `data`) arrive whole and are kept separate.

  Args:
    blocks: Existing list of accumulated thinking blocks.
    new: New list of thinking block deltas from the stream chunk.

  Returns:
    Updated list of thinking block dictionaries.
  """
  out = [dict(b) for b in blocks]
  for b in new:
    if not isinstance(b, dict):
      continue
    last = out[-1] if out else None
    if (
        last is None
        or last.get("signature")
        or last.get("data")
        or b.get("data")
        or last.get("type") != b.get("type")
    ):
      out.append(dict(b))
      continue
    last["thinking"] = (last.get("thinking") or "") + (b.get("thinking") or "")
    if b.get("signature"):
      last["signature"] = b["signature"]
  return out


def signed(block: Any) -> bool:
  """Returns whether `block` has a `signature` or redacted `data` field.

  Args:
    block: Candidate thinking block dictionary.

  Returns:
    `True` if Claude will accept `block` in a subsequent turn, else `False`.
  """
  return isinstance(block, dict) and bool(
      block.get("signature") or block.get("data")
  )


def drop_thinking(
    message: dict[str, Any], unless: Any = lambda block: False
) -> dict[str, Any]:
  """Filters `thinking_blocks` in `message`, keeping blocks matching `unless`.

  Args:
    message: Assistant message dictionary to modify in place.
    unless: Predicate `unless(block)` returning `True` for blocks to keep.

  Returns:
    The modified `message` dictionary.
  """
  if isinstance(message.get("thinking_blocks"), list):
    message["thinking_blocks"] = [
        b for b in message["thinking_blocks"] if unless(b)
    ]
  fields = message.get("provider_specific_fields")
  if isinstance(fields, dict) and isinstance(
      fields.get("thinking_blocks"), list
  ):
    message["provider_specific_fields"] = {
        **fields,
        "thinking_blocks": [b for b in fields["thinking_blocks"] if unless(b)],
    }
  return message


def marked(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Returns the messages a Chat Completions call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control` (2 of Claude's 4 cache breakpoints), so every turn reads the
  conversation so far from the cache instead of paying for all of it again.
  The stored conversation stays as it is.

  Args:
    messages: The conversation so far.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def response_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Converts Chat Completions messages into Responses API input items.

  Assistant turns produced by the Responses API are replayed using their saved
  output items (including encrypted reasoning). Each function call takes its id
  and name from the turn's stored tool call, and its arguments as
  `parse_arguments` rewrote them.

  Args:
    messages: Conversation messages in Chat Completions format.

  Returns:
    The `input` list for a Responses API call.
  """
  items = []
  for m in messages:
    if m["role"] == "tool":
      items.append({
          "type": "function_call_output",
          "call_id": m["tool_call_id"],
          "output": m["content"],
      })
    elif m["role"] != "assistant":
      items.append({"role": m["role"], "content": m["content"]})
    elif "output_items" in m:
      calls = iter(m.get("tool_calls") or [])
      for item in m["output_items"]:
        call = None
        if item.get("type") == "function_call":
          call = next(calls, None)
        if call:
          item = {
              **item,
              "call_id": call["id"],
              "name": call["function"]["name"],
              "arguments": call["function"]["arguments"],
          }
        items.append(item)
    else:
      if m.get("content"):
        items.append({"role": "assistant", "content": m["content"]})
      items += [
          {
              "type": "function_call",
              "call_id": c["id"],
              "name": c["function"]["name"],
              "arguments": c["function"]["arguments"],
          }
          for c in m.get("tool_calls") or []
      ]
  return items


def chat_usage(usage: Any) -> Any:
  """Returns Responses API `usage` in the shape `record` and `report` read.

  Args:
    usage: A Responses API usage object, or None.

  Returns:
    An object with `prompt_tokens`, `completion_tokens` and
    `prompt_tokens_details.cached_tokens`, as Chat Completions reports them, or
    None.
  """
  if usage is None:
    return None
  details = getattr(usage, "input_tokens_details", None)
  return types.SimpleNamespace(
      prompt_tokens=usage.input_tokens or 0,
      completion_tokens=usage.output_tokens or 0,
      prompt_tokens_details=types.SimpleNamespace(
          cached_tokens=getattr(details, "cached_tokens", 0) or 0
      ),
  )


class MCPServer(taskbridge.MCPClient):
  """Client wrapper for a single task MCP server and its discovered tools."""

  def __init__(self, session: taskbridge.Session, spec: dict[str, Any]):
    super().__init__(session, spec["url"], client="custom-harness")
    self.name = spec["name"]
    self.tools: list[dict[str, Any]] = []

  async def start(self) -> None:
    """Initializes the MCP session and fetches the server's tool list."""
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name: str, arguments: dict[str, Any]) -> str:
    """Calls tool `name` on the MCP server and formats the result as text.

    Args:
      name: Unprefixed MCP tool name on this server.
      arguments: Tool input arguments dictionary.

    Returns:
      Formatted text output (prefixed with `error: ` if `isError` is set).
    """
    result = await self.call_tool(name, arguments)
    parts = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[:TOOL_RESULT_CHARS])
      elif kind == "resource_link":  # its uri, name and mimeType
        parts.append(json.dumps(item)[:TOOL_RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


class Reply:
  """Accumulates a streamed chat-completion response and its tool calls."""

  def __init__(self):
    self.text, self.reasoning, self.calls, self.usage, self.finish = (
        "",
        "",
        {},
        None,
        None,
    )
    self.extra = {}  # fields beyond DELTA_FIELDS, sent back with the message
    self._by_index, self._by_id, self._last = {}, {}, None

  def add_call(self, part: Any) -> None:
    """Adds one streamed tool-call delta to the accumulated calls.

    Groups deltas by `index`, or by `id` when an endpoint omits or reuses
    `index`. Deltas with neither continue the most recent call unless
    `_another_call` detects a new call boundary. Preserves provider-specific
    extra fields on both the call and its `function`.

    Args:
      part: Streamed tool-call delta object from a completion chunk.
    """
    index, call_id = (
        getattr(part, "index", None),
        getattr(part, "id", None) or "",
    )
    function = getattr(part, "function", None)
    name = (getattr(function, "name", None) or "") if function else ""
    key = self._by_index.get(index) if index is not None else None
    if (
        key is not None
        and call_id
        and self.calls[key]["id"] not in ("", call_id)
    ):
      key = None
    if (
        key is not None
        and not call_id
        and name
        and self._another_call(self.calls[key], name)
    ):
      key = None
    if key is None and call_id:
      key = self._by_id.get(call_id)
    if (
        key is None
        and index is None
        and not call_id
        and self._last is not None
        and not (name and self._another_call(self.calls[self._last], name))
    ):
      key = self._last
    if key is None:
      key = len(self.calls)
      self.calls[key] = {
          "id": "",
          "name": "",
          "arguments": "",
          "extra": {},
          "function_extra": {},
      }
    if index is not None:
      self._by_index[index] = key
    if call_id:
      self._by_id[call_id] = key
    call = self.calls[key]
    call["id"] = call["id"] or call_id
    call["name"] = call["name"] or name
    call["arguments"] += (
        (getattr(function, "arguments", None) or "") if function else ""
    )
    call["extra"] = merged(call["extra"], extra_fields(part, CALL_FIELDS))
    if function:
      call["function_extra"] = merged(
          call["function_extra"], extra_fields(function, FUNCTION_FIELDS)
      )
    self._last = key

  @staticmethod
  def _another_call(call: dict[str, Any], name: str) -> bool:
    """Checks whether a nameless-ID delta for `name` starts a new tool call.

    Returns `True` when `call` already has a function name and either `name`
    differs or `call["arguments"]` is already a complete JSON object.

    Args:
      call: Currently accumulating tool-call dictionary.
      name: Function name on the incoming delta.

    Returns:
      `True` if the delta begins a separate tool call, else `False`.
    """
    if not call["name"]:
      return False
    if name != call["name"]:
      return True
    try:
      return isinstance(json.loads(call["arguments"]), dict)
    except ValueError:
      return False

  def message(self) -> dict[str, Any]:
    """Builds the assistant message dict for the conversation history.

    Preserves provider-specific fields while stripping unsigned thinking blocks
    that Claude would reject.

    Returns:
      The formatted assistant message dictionary.
    """
    message = {**self.extra, "role": "assistant", "content": self.text or None}
    if self.calls:
      message["tool_calls"] = [
          {
              **c["extra"],
              "id": c["id"],
              "type": "function",
              "function": {
                  **c["function_extra"],
                  "name": c["name"],
                  "arguments": c["arguments"],
              },
          }
          for c in self.calls.values()
      ]
    if self.reasoning:
      message["reasoning_content"] = self.reasoning
    return drop_thinking(message, unless=signed)


class OutOfTime(Exception):  # pylint: disable=g-bad-exception-name
  """Raised when retrying a failed model call would exceed the time budget."""


class CutOff(asyncio.TimeoutError):  # pylint: disable=g-bad-exception-name
  """Raised when a streamed reply is cut off by its per-call deadline."""


class TokenCapExceeded(Exception):
  """Hard cumulative token/call cap hit; no further model calls allowed."""


class PhaseTokenBudgetExceeded(Exception):
  """This phase used its input-token share; end it, keep global budget."""


class StreamBadRequest(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream reports a non-retryable bad request error.

  OpenAI streams report errors via `type` and `code` strings (such as
  `invalid_request_error` or `context_length_exceeded`) instead of an HTTP 400
  status. Treating them as 400-equivalent allows `remedy()` to adjust the
  request rather than retrying it unchanged.
  """


# `type` or `code` values of an in-stream error that mark a bad request
BAD_REQUEST = frozenset({
    "invalid_request_error",
    "context_length_exceeded",
    "invalid_value",
    "invalid_prompt",
})


def stream_error(error: Any) -> openai.OpenAIError:
  """Classifies an in-stream error object as a bad request or a truncated stream.

  Args:
    error: Error object or dict reported inside an SSE stream.

  Returns:
    `StreamBadRequest` if the error type, code, or message indicates an invalid
    request or context overflow; otherwise `StreamCut` so the call is retried.
  """
  def field(name: str) -> Any:
    if isinstance(error, dict):
      return error.get(name)
    return getattr(error, name, None)

  message = str(field("message") or "")
  named = {field("type"), field("code")} & BAD_REQUEST
  if named or CONTEXT_FULL.search(message):
    return StreamBadRequest(message)
  return StreamCut(f"the stream reported an error: {message}")


class StreamCut(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream ends before reporting a finish reason.

  Indicates a dropped connection, proxy timeout, or transient in-stream error.
  The partial response is discarded and the call is retried.
  """


class Agent:
  """Manages the conversation, tool execution, and context compaction loop."""

  def __init__(self, session: taskbridge.Session):
    self.session = session
    self.tools = list(TOOLS)
    self.mcp: dict[str, tuple[MCPServer, dict[str, Any]]] = {}
    self.messages: list[dict[str, Any]] = []
    self.prompt_tokens = 0
    # Each call asks for output_limit(): output_ceiling (MAX_OUTPUT_TOKENS,
    # lowered by shrink_output when the endpoint refuses that many), or less
    # when the context window has less room beside the prompt.
    self.output_ceiling = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
    self.context_window: int | None = None  # learned from a context-full error
    self.max_output = self.output_ceiling  # the limit the last call asked for
    # max_tokens once an endpoint refuses this one
    self.token_limit = "max_completion_tokens"
    # empty once an endpoint refuses it
    self.effort = {"reasoning_effort": EFFORT}
    # whether calls go to the Responses API rather than Chat Completions
    self.responses = MODEL.lower().startswith(RESPONSES_MODELS)
    self.finish_margin = FINISH_MARGIN_SEC
    # ledger-verify phase state (set by prepare()/run_phase())
    self.all_tools: list[dict[str, Any]] = list(TOOLS)
    self.mcp_text = ""
    self.phase_name = "worker"
    self.phase_stop_at = float(FINISH_MARGIN_SEC)  # seconds-left floor
    self.phase_final = True   # only worker/fix text becomes final_message
    self.phase_text = ""
    self.allowed_tools: set[str] | None = None  # None = all; "mcp" = MCP tools
    self.read_only_mcp = False
    self.total_tokens = {"input": 0, "output": 0, "cache_read": 0}
    # token-cap hardening state (env read per Agent so tests/runs override)
    self.input_token_cap = _env_int(
        "PLE_INPUT_TOKEN_CAP", DEFAULT_INPUT_TOKEN_CAP)
    self.output_token_cap = _env_int(
        "PLE_OUTPUT_TOKEN_CAP", DEFAULT_OUTPUT_TOKEN_CAP)
    self.max_model_calls = _env_int(
        "PLE_MAX_MODEL_CALLS", DEFAULT_MAX_MODEL_CALLS)
    self.max_retries_per_call = _env_int(
        "PLE_MAX_RETRIES_PER_CALL", DEFAULT_MAX_RETRIES_PER_CALL)
    self.phase_input_shares = _phase_input_shares()
    self.phase_input_tokens: dict[str, int] = {}
    self.model_calls = 0
    self.cap_exceeded = False
    self.cap_reason = ""
    self.deliverables: list[str] = []
    self.zip_paths: list[str] = []
    self.snapshot_before: dict[str, str] = {}
    self._soft_warned: set[int] = set()
    self._pending_soft: int | None = None
    self._skeleton_checked = False

  async def prepare(self) -> None:
    """Connects MCP tools once; phases then share them."""
    self.mcp_text = await self.connect_mcp()
    self.all_tools = list(self.tools)
    left = self.session.time_left()
    self.finish_margin = (
        FINISH_MARGIN_SEC
        if left is None
        else min(FINISH_MARGIN_SEC, max(left, 0) / 4)
    )

  def system_prompt(self, template: str) -> str:
    left = self.session.time_left()
    return template.format(
        workdir=self.session.workdir,
        mcp=self.mcp_text,
        minutes=int(left / 60) if left else "unlimited",
        ledger=LEDGER_PATH,
    )

  async def run_phase(
      self,
      name: str,
      template: str,
      user: str,
      allowed: set[str] | None,
      stop_at: float,
      wrap_sec: float = FINISH_MARGIN_SEC,
      max_elapsed: float | None = None,
      final: bool = False,
      messages: list[dict[str, Any]] | None = None,
  ) -> str:
    """Runs one phase (planner/worker/verifier/fix) of the agent loop.

    The loop itself is upstream custom-openai: streaming, retries, context
    compaction, MCP tools. A phase ends when the model answers without tool
    calls, when `stop_at` seconds remain before the task deadline (after a
    tool-less wrap-up call of at most `wrap_sec`), or when `max_elapsed`
    seconds of wall time have passed in this phase -- whichever is first.
    `messages` continues an existing conversation (fix rounds); otherwise a
    fresh conversation starts from `template` + `user`, which is what makes
    the verifier independent of the worker's reasoning.
    """
    self.phase_name = name
    self.phase_stop_at = float(stop_at)
    self.phase_final = final
    self.phase_text = ""
    self.allowed_tools = allowed
    self.read_only_mcp = name in ("planner", "verifier")
    self.tools = [
        t for t in self.all_tools
        if allowed is None
        or t["function"]["name"] in allowed
        or ("mcp" in allowed and t["function"]["name"] not in BUILTIN_TOOLS)
    ]
    if messages is not None:
      self.messages = messages
      self.messages.append({"role": "user", "content": user})
    else:
      self.messages = [
          {"role": "system", "content": self.system_prompt(template)},
          {"role": "user", "content": user},
      ]
    self.prompt_tokens = 0
    started = time.monotonic()
    await self.session.log(
        f"phase {name}: stop_at={int(stop_at)}s left, "
        f"max_elapsed={max_elapsed}, tools={len(self.tools)}"
    )
    nudges, head = 0, ""
    while True:
      left = self.session.time_left()
      elapsed = time.monotonic() - started
      if left is not None and left <= stop_at + wrap_sec:
        return await self.finish("Time is up for this phase.", floor=stop_at)
      if max_elapsed is not None and elapsed >= max_elapsed:
        return await self.finish(
            "This phase's time budget is used up.", floor=stop_at
        )
      if self._pending_soft is not None:
        pct, self._pending_soft = self._pending_soft, None
        self.messages.append({"role": "user", "content": (
            f"HARNESS TOKEN BUDGET: {pct}% of the input-token cap used. "
            "Wrap up: deliverable skeletons/files first, no new source "
            "reads, finish and summarise.")})
      try:
        reply = await self.complete(head=head)
      except TokenCapExceeded:
        return await self.cap_finish()
      except PhaseTokenBudgetExceeded:
        return await self.finish(
            "This phase's token budget is used up.", floor=stop_at)
      except OutOfTime:
        return await self.finish(
            "Time is almost up, and the model is not answering.",
            floor=stop_at,
        )
      except CutOff:
        return await self.finish("Time is almost up.", floor=stop_at)
      arguments = [parse_arguments(call) for call in reply.calls.values()]
      if reply.text or reply.calls:
        self.messages.append(reply.message())
      text = visible(head + reply.text)
      if text:
        self.phase_text = text
        if final:
          self.session.final_message = text
      if not reply.calls:
        if visible(reply.text) and reply.finish == "length":
          nudges, head = 0, head + reply.text
          self.messages.append({
              "role": "user",
              "content": (
                  f"Your reply was cut off at the {self.max_output}-token"
                  " output limit. Continue where it stopped, and put long"
                  " content in files with write_file rather than in a reply."
              ),
          })
          continue
        if visible(reply.text) or nudges >= 2:
          return text or self.phase_text
        nudges += 1
        self.messages.append({
            "role": "user",
            "content": (
                "Continue this phase; when it is done, answer with "
                "your result for this phase."
            ),
        })
        continue
      nudges, head = 0, ""
      for call, args in zip(reply.calls.values(), arguments):
        result = (
            await self.run_tool(call["name"], args)
            if isinstance(args, dict)
            else args
        )
        if reply.finish == "length" and isinstance(args, str):
          result += (
              f" Your reply hit the {self.max_output}-token output limit; write"
              " large files in parts."
          )
        self.messages.append(
            {"role": "tool", "tool_call_id": call["id"], "content": result}
        )
      left = self.session.time_left()
      if left is not None:
        self.messages[-1]["content"] += (
            f"\n[{max(0, int((left - stop_at) // 60))} minutes left "
            f"in this phase; {int(left // 60)} minutes left in total]"
        )
      if (name == "worker" and not self._skeleton_checked
          and self.input_token_cap
          and self.total_tokens["input"] >= 0.25 * self.input_token_cap):
        self._skeleton_checked = True
        missing = await _missing_deliverables(self, self.deliverables)
        if missing or not self.deliverables:
          self.messages.append({"role": "user", "content": (
              "HARNESS SKELETON CHECK (25% token budget): deliverables "
              "missing: " + (", ".join(missing) or
              "(paths not extracted; derive exact paths from the task)")
              + ". Create every skeleton at its exact path NOW, with real "
              "structure, before any further analysis or source reading.")})
      if self.prompt_tokens > self.compact_at():
        await self.compact()

  async def finish(self, why: str, floor: float = 0) -> str:
    """Prompts the model for a final summary without tools when time is up.

    Args:
      why: Reason string prepended to the wrap-up prompt.

    Returns:
      The final summary text, falling back to `self.session.final_message`.
    """
    self.messages.append({
        "role": "user",
        "content": (
            f"{why} Stop working now and answer with your final "
            "summary: what you delivered, where, and the key results."
        ),
    })
    left = self.session.time_left()
    # The wrap-up call may use the time above this phase's floor, at most a
    # taskbridge.time_share of what is left and at least 5 seconds of it.
    if left is None:
      reserve = 0
    else:
      usable = max(0.0, left - floor)
      if usable < 5:
        return self.phase_text or (
            self.session.final_message if self.phase_final else ""
        )
      reserve = left - min(usable, max(5, taskbridge.time_share(left, 30)))
    try:
      text = visible(
          (
              await self.complete(tool_choice="none", reserve=reserve, head="")
          ).text
      )
    except (CutOff, openai.OpenAIError, OutOfTime, TokenCapExceeded,
            PhaseTokenBudgetExceeded):
      text = ""
    if text and self.phase_final:
      self.session.final_message = text
    return text or self.phase_text or (
        self.session.final_message if self.phase_final else ""
    )

  def input_fraction(self) -> float:
    if not self.input_token_cap:
      return 0.0
    return self.total_tokens["input"] / self.input_token_cap

  def check_token_budget(self) -> None:
    """Pre-call enforcement: raises before spending past any cap."""
    estimate = self.estimate_prompt_tokens()
    if self.cap_exceeded:
      raise TokenCapExceeded(self.cap_reason or "token cap exceeded")
    if self.max_model_calls and self.model_calls >= self.max_model_calls:
      raise TokenCapExceeded(
          f"max model calls {self.max_model_calls} reached")
    if self.input_token_cap and (
        self.total_tokens["input"] + estimate > self.input_token_cap):
      raise TokenCapExceeded(
          f"input cap {self.input_token_cap}: used "
          f"{self.total_tokens['input']} + est {estimate}")
    if self.output_token_cap and (
        self.total_tokens["output"] >= self.output_token_cap):
      raise TokenCapExceeded(
          f"output cap {self.output_token_cap} reached")
    if self.phase_name == "fix" and self.input_token_cap and (
        self.total_tokens["input"] + estimate
        > 0.90 * self.input_token_cap):
      raise PhaseTokenBudgetExceeded(
          f"fix 90% cap ceiling: used {self.total_tokens['input']} "
          f"+ est {estimate} of {self.input_token_cap}")
    share = self.phase_input_shares.get(self.phase_name)
    if share is not None and self.input_token_cap:
      used = self.phase_input_tokens.get(self.phase_name, 0)
      if used + estimate > share * self.input_token_cap:
        raise PhaseTokenBudgetExceeded(
            f"{self.phase_name} share {share:.0%} of "
            f"{self.input_token_cap}: used {used} + est {estimate}")

  async def cap_finish(self) -> str:
    """Deterministic kill-switch finish: no model call, clean exit text."""
    if not self.cap_exceeded:
      self.cap_exceeded = True
      self.cap_reason = self.cap_reason or "token cap exceeded"
    # Deterministic deliverable re-check + packaging attempt, no model
    # call: a cap kill inside fix must not strand an unpackaged zip or
    # silently claim deliverables that are not on disk (solar #51/#56).
    missing: list[str] = []
    try:
      if self.zip_paths:
        await _ensure_zip_deliverables(
            self, self.zip_paths, self.deliverables,
            self.snapshot_before, force=set(self.zip_paths))
      missing = await _missing_deliverables(self, self.deliverables)
    except Exception as exc:  # re-check must never block clean exit
      await self.session.log(f"cap deliverable re-check failed: {exc}")
    await self.session.log(
        f"CAP_DELIVERABLE_RECHECK missing={missing}")
    await self.session.log(
        f"TOKEN_CAP_KILL phase={self.phase_name} "
        f"input={self.total_tokens['input']} "
        f"output={self.total_tokens['output']} "
        f"cache_read={self.total_tokens['cache_read']} "
        f"calls={self.model_calls} reason={self.cap_reason}")
    text = self.phase_text or (
        self.session.final_message if self.phase_final else "")
    note = (f"[Harness token cap reached ({self.cap_reason}); stopped "
            f"model calls at input={self.total_tokens['input']}, "
            f"output={self.total_tokens['output']}, "
            f"calls={self.model_calls}. Deliverables packaged as-is."
            + (f" Missing deliverables: {', '.join(missing)}."
               if missing else
               " Deliverable re-check: all present."
               if self.deliverables else "")
            + "]")
    out = (text + "\n\n" + note) if text else note
    if self.phase_final:
      self.session.final_message = out
    return out

  async def connect_mcp(self) -> str:
    """Connects to the task's MCP servers and registers their tools.

    Exposes a small set of MCP tools directly as OpenAI functions; for larger
    tool sets, lists their names in the system prompt and exposes `mcp_find`
    and `mcp_call`.

    Returns:
      The system-prompt section describing the available MCP tools.
    """
    for spec in self.session.mcp_servers:
      server = MCPServer(self.session, spec)
      try:
        await server.start()
      except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
        await self.session.log(f"MCP server {server.name} unavailable: {exc}")
        continue
      for t in server.tools:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
        self.mcp[unique_name(name, self.mcp)] = (server, t)
      await self.session.log(
          f"MCP server {server.name}: {len(server.tools)} tools"
      )
    if not self.mcp:
      return ""
    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {
                        k: v
                        for k, v in (t.get("inputSchema") or {}).items()
                        if k != "$schema"
                    }
                    or {"type": "object", "properties": {}}
                ),
            },
        }
        for name, (_, t) in self.mcp.items()
    ]
    if (
        len(json.dumps(functions)) <= DIRECT_MCP_CHARS
        and len(self.tools) + len(functions) <= MAX_TOOLS
    ):
      self.tools += functions
      return MCP_DIRECT
    self.tools += MCP_TOOLS
    servers: dict[str, list[str]] = {}
    for name, (server, _) in self.mcp.items():
      servers.setdefault(server.name, []).append(name)
    return MCP_CATALOG.format(
        catalog="\n".join(
            f"{s}: {', '.join(names)}" for s, names in servers.items()
        )
    )

  def find_mcp(self, query: str) -> str:
    """Finds MCP tools matching `query` and formats their schemas.

    Returns as many matching tool schemas as fit within `TOOL_RESULT_CHARS`
    (always at least one, without truncating any individual schema).

    Args:
      query: Tool name or search keywords.

    Returns:
      Formatted descriptions and JSON parameter schemas of matching tools.
    """
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item):
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(self.mcp.items(), key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return (
          f"no tool matches {query!r}; the names are listed in the system"
          " prompt"
      )
    found = [
        f"{name}: {(t.get('description') or '')[:400]}\nparameters:"
        f" {json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    ]
    while len(found) > 1 and len("\n\n".join(found)) > TOOL_RESULT_CHARS:
      found.pop()
    return "\n\n".join(found)

  async def complete(
      self,
      tool_choice: str = "auto",
      reserve: float | None = None,
      head: str | None = None,
  ) -> Reply:
    """Streams one model completion with retries and context-limit recovery.

    Stops streaming `reserve` seconds before the task deadline. Automatically
    adapts token limit parameters, shrinks output ceilings, or compacts the
    conversation when the endpoint reports a context-length error.

    Args:
      tool_choice: OpenAI `tool_choice` value (`"auto"` or `"none"`).
      reserve: Seconds before the task deadline at which to cut off the call.
      head: Prefix text from a prior length-truncated reply, if continuing.

    Returns:
      The completed `Reply` object.

    Raises:
      OutOfTime: If a transient error occurs and there is not enough time left
        to wait and retry.
      CutOff: If the response is still streaming when `reserve` is reached.
      openai.APIError: If a non-retryable API error occurs or retries are
        exhausted.
      StreamCut: If every stream, retries included, ends without a finish
        reason.
    """
    reserve = self.phase_stop_at if reserve is None else reserve
    waits = iter(RETRY_WAITS[:self.max_retries_per_call])
    while True:
      self.check_token_budget()
      self.model_calls += 1
      try:
        reply = await self.stream(self.messages, tool_choice, reserve, head)
        if reply.finish is None:
          raise StreamCut("the stream ended without a finish reason")
        await self.record(reply)
        return reply
      except openai.APIStatusError as exc:
        if exc.status_code in (400, 413) and await self.remedy(str(exc)):
          continue
        if not (exc.status_code in (408, 409, 429) or exc.status_code >= 500):
          raise
        failure = exc
      except StreamBadRequest as exc:
        if await self.remedy(str(exc)):
          continue
        raise
      # a connection error, a timeout, or a stream that errored or ended early
      except (openai.APIError, StreamCut) as exc:
        failure = exc
      wait = next(waits, None)
      if wait is None:
        raise failure
      hinted = re.search(r"try again in ([0-9.]+)s", str(failure))
      if hinted:
        wait = max(wait, float(hinted.group(1)) + 2)
      if "429" in str(failure):
        wait = wait + random.uniform(0, wait * 0.25)  # jitter, never parallel
      left = self.session.time_left()
      if left is not None and left - wait < reserve:
        await self.session.log(
            f"model call failed ({str(failure)[:300]}); no time left to wait"
            f" {wait}s"
        )
        raise OutOfTime(str(failure)[:300]) from failure
      await self.session.log(
          f"model call failed ({str(failure)[:300]}); again in {wait}s"
      )
      await asyncio.sleep(wait)

  async def remedy(self, error: str) -> bool:
    """Adjusts request parameters for the next call after a bad request.

    Args:
      error: The error message returned by a 400 response or stream failure.

    Returns:
      True if the request parameters were adjusted and the call can be retried.
    """
    if CONTEXT_FULL.search(error):
      # The conversation does not fit. Try in this order:
      # 1. fewer output tokens, when the error shows that alone makes room
      #    (restored as the prompt shrinks);
      # 2. compact() what the model has already read;
      # 3. fewer output tokens anyway, when the error did not give the
      #    prompt's size;
      # 4. cut_unread(), the tool results the model has not read yet.
      sent, measured = self.max_output, self.learn_context(error)
      if (
          measured
          and self.room() >= MIN_OUTPUT
          and self.output_limit() < sent
      ):
        return True
      return bool(
          await self.compact(force=True)
          or (not measured and self.output_limit() < sent)
          or self.cut_unread()
      )
    return (
        self.drop_unsupported_field(error)
        or self.use_responses(error)
        or self.use_max_tokens(error)
        or self.drop_effort(error)
        or self.shrink_output(error)
    )

  def drop_unsupported_field(self, error: str) -> bool:
    """Strips a message property the endpoint refuses when echoed back.

    Some endpoints (e.g. Groq serving gpt-oss) send extra fields on the
    assistant delta and then reject the history containing them with a 400
    naming the property. Remove it everywhere and never echo it again.

    Args:
      error: The error message returned by a 400 response.

    Returns:
      True if a field was found and stripped, so the call can be retried.
    """
    match = re.search(r"property '([A-Za-z0-9_]+)' is unsupported", error)
    if not match or not UNSUPPORTED.search(error):
      return False
    field = match.group(1)
    DROPPED_FIELDS.add(field)
    stripped = False
    for message in self.messages:
      if field in message:
        del message[field]
        stripped = True
      for call in message.get("tool_calls") or []:
        if field in call:
          del call[field]
          stripped = True
        if field in (call.get("function") or {}):
          del call["function"][field]
          stripped = True
    return stripped

  def use_responses(self, error: str) -> bool:
    """Switches to the Responses API if a Chat Completions 400 points there.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if calls now go to the Responses API.
    """
    if self.responses or not RESPONSES_ONLY.search(error):
      return False
    self.responses = True
    return True

  def use_max_tokens(self, error: str) -> bool:
    """Switches to `max_tokens` if `error` rejects `max_completion_tokens`.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if the token limit parameter was switched to `max_tokens`.
    """
    if (
        self.token_limit != "max_completion_tokens"
        or "max_completion_tokens" not in error
        or not UNSUPPORTED.search(error)
    ):
      return False
    self.token_limit = "max_tokens"
    return True

  def drop_effort(self, error: str) -> bool:
    """Stops sending `reasoning_effort` once an endpoint refuses it.

    A model without reasoning, or a server that does not know the parameter,
    answers `400` naming it (`reasoning.effort` on the Responses API).

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if `reasoning_effort` was being sent and is now dropped.
    """
    if not self.effort or not re.search(r"reasoning[._]effort", error):
      return False
    self.effort = {}
    return True

  def shrink_output(self, error: str) -> bool:
    """Lowers `output_ceiling` when `error` indicates a smaller output limit.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if `output_ceiling` was reduced, else `False`.
    """
    if UNSUPPORTED.search(error):
      return False
    limit = re.search(r"(\d+)\s*\(exclusive\)", error)
    stated = re.search(
        r"at most (\d+)|(\d+), which is the maximum|maximum (?:allowed"
        r" )?(?:number of )?(?:output|"
        r"completion) tokens (?:is |of )?(\d+)",
        error,
        re.I,
    )
    if limit:
      new = int(limit.group(1)) - 1
    elif stated:
      new = int(next(g for g in stated.groups() if g))
    elif re.search(
        r"max_?(completion_)?tokens|maxOutputTokens|output tokens", error, re.I
    ):
      new = self.max_output // 2
    else:
      return False
    if new >= self.max_output or new < MIN_OUTPUT:
      return False
    self.output_ceiling = new
    return True

  def learn_context(self, error: str) -> bool:
    """Extracts context window and prompt token counts from `error`.

    Args:
      error: Error message string from a context-length `APIStatusError`.

    Returns:
      `True` if both `context_window` and `prompt_tokens` are now known.
    """
    window, prompt = WINDOW_RE.search(error), PROMPT_RE.search(error)
    if window:
      self.context_window = int(next(g for g in window.groups() if g))
    if prompt:
      self.prompt_tokens = int(next(g for g in prompt.groups() if g))
    return bool(prompt and self.context_window)

  def room(self) -> int | None:
    """Returns remaining output token capacity in the known context window.

    Returns:
      Available tokens beside the prompt, or `None` if the window size is
      unknown.
    """
    return (
        self.context_window - self.prompt_tokens - CONTEXT_MARGIN
        if self.context_window
        else None
    )

  def output_limit(self) -> int:
    """Computes the max output tokens to request on the next completion call.

    Returns:
      `output_ceiling`, clamped down to `room()` when known (never below
      `MIN_OUTPUT`).
    """
    room = self.room()
    return (
        self.output_ceiling
        if room is None
        else max(MIN_OUTPUT, min(self.output_ceiling, room))
    )

  def compact_at(self) -> int:
    """Returns the prompt token threshold at which to trigger compaction.

    Returns:
      `COMPACT_AT_TOKENS`, or a lower threshold when the known context window
      requires more room for output.
    """
    if not self.context_window:
      return COMPACT_AT_TOKENS
    room = min(self.output_ceiling, self.context_window // 2)
    return max(
        self.context_window // 4,
        min(COMPACT_AT_TOKENS, self.context_window - room - CONTEXT_MARGIN),
    )

  def estimate_prompt_tokens(self) -> int:
    """Estimates prompt token count at four JSON characters per token.

    Skips `output_items`, which repeat a Responses API turn's text and calls
    plus encrypted reasoning whose length does not track its token count.

    Returns:
      Estimated number of tokens in `self.messages`.
    """
    return (
        sum(
            len(json.dumps({k: v for k, v in m.items() if k != "output_items"}))
            for m in self.messages
        )
        // 4
    )

  async def stream(
      self,
      messages: list[dict[str, Any]],
      tool_choice: str,
      reserve: float,
      head: str | None = None,
  ) -> Reply:
    """Streams a single chat completion call up to `reserve` seconds before end.

    If `head` is provided and the stream is cut off or cancelled, updates
    `self.session.final_message` with `visible(head + reply.text)`.

    Args:
      messages: Conversation message list to send.
      tool_choice: OpenAI `tool_choice` setting (`"auto"` or `"none"`).
      reserve: Seconds to hold back before the session deadline.
      head: Prefix text from an earlier truncated response, or `None`.

    Returns:
      The accumulated `Reply` instance.

    Raises:
      CutOff: If the stream times out at `left - reserve`.
      asyncio.CancelledError: If the task is cancelled during streaming.
    """
    left = self.session.time_left()
    self.max_output = self.output_limit()
    reply = Reply()

    async def read():
      if self.responses:
        await self.respond(reply, messages, tool_choice)
        return
      stream = await client.chat.completions.create(
          model=MODEL,
          messages=marked(messages),
          tools=self.tools,
          tool_choice=tool_choice,
          stream=True,
          stream_options={"include_usage": True},
          **self.effort,
          **{self.token_limit: self.max_output},
      )
      async for chunk in stream:
        reply.usage = chunk.usage or reply.usage
        if not chunk.choices:
          continue
        delta = chunk.choices[0].delta
        reply.finish = chunk.choices[0].finish_reason or reply.finish
        reply.text += delta.content or ""
        reply.reasoning += (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None)
            or ""
        )
        reply.extra = merged(reply.extra, extra_fields(delta, DELTA_FIELDS))
        for part in delta.tool_calls or []:
          reply.add_call(part)

    try:
      await asyncio.wait_for(read(), None if left is None else left - reserve)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
      if head is not None:
        self.session.final_message = (
            visible(head + reply.text) or self.session.final_message
        )
      if isinstance(exc, asyncio.CancelledError):
        raise
      raise CutOff() from None
    except openai.APIError as exc:
      # the SDK raises an error sent inside a chat stream as an APIError
      said = {
          "message": getattr(exc, "message", None) or str(exc),
          "type": getattr(exc, "type", None),
          "code": getattr(exc, "code", None),
      }
      if isinstance(exc, openai.APIStatusError) or isinstance(
          stream_error(said), StreamCut
      ):
        raise
      raise StreamBadRequest(said["message"]) from exc
    for n, call in reply.calls.items():
      call["id"] = call["id"] or f"call_{n}_{len(self.messages)}"
      # some open models leak chat-template tokens into it
      call["name"] = call["name"].split("<|")[0].strip()
    return reply

  async def respond(
      self, reply: Reply, messages: list[dict[str, Any]], tool_choice: str
  ) -> None:
    """Streams a single Responses API call into `reply`.

    Keeps the conversation in Chat Completions format and converts it on each
    call via `response_input`. Because `store=False`, each response's output
    items (including encrypted reasoning) are saved and echoed back on
    subsequent turns. If the stream ends before `response.completed` or
    `response.incomplete`, `reply.finish` remains `None` so the call is retried.

    Args:
      reply: The `Reply` to populate as events arrive.
      messages: Conversation message list to send.
      tool_choice: `"auto"` or `"none"`.

    Raises:
      StreamCut: If the stream reports a transient error.
      StreamBadRequest: If the stream reports a non-retryable bad request.
    """
    effort = self.effort.get("reasoning_effort")
    stream = await client.responses.create(
        model=MODEL,
        input=response_input(messages),
        tools=[
            {"type": "function", **t["function"], "strict": False}
            for t in self.tools
        ],
        tool_choice=tool_choice,
        stream=True,
        store=False,
        include=["reasoning.encrypted_content"],
        max_output_tokens=self.max_output,
        **({"reasoning": {"effort": effort}} if effort else {}),
    )
    async for event in stream:
      kind = getattr(event, "type", "")
      if kind == "response.output_text.delta":
        reply.text += event.delta or ""
      elif kind in ("error", "response.failed"):
        raise stream_error(
            getattr(getattr(event, "response", None), "error", None) or event
        )
      elif kind in ("response.completed", "response.incomplete"):
        done = event.response
        items = [i.model_dump(exclude_none=True) for i in done.output or []]
        reply.extra = {"output_items": items}
        reply.text = "".join(
            part.get("text", "")
            for item in items
            if item.get("type") == "message"
            for part in item.get("content") or []
            if part.get("type") == "output_text"
        )
        for item in items:
          if item.get("type") == "function_call":
            reply.calls[len(reply.calls)] = {
                "id": item.get("call_id") or "",
                "name": item.get("name") or "",
                "arguments": item.get("arguments") or "",
                "extra": {},
                "function_extra": {},
            }
        reply.usage = chat_usage(done.usage)
        reason = getattr(done.incomplete_details, "reason", None)
        if kind == "response.completed":
          reply.finish = "tool_calls" if reply.calls else "stop"
        else:
          reply.finish = reason if reason == "content_filter" else "length"

  async def record(self, reply: Reply) -> None:
    """Updates `prompt_tokens` from `reply` and reports token usage.

    Args:
      reply: Completed `Reply` from `stream()`.
    """
    if reply.usage is None:
      self.prompt_tokens = self.estimate_prompt_tokens()
      return
    self.prompt_tokens = reply.usage.prompt_tokens or 0
    inp = reply.usage.prompt_tokens or 0
    out = reply.usage.completion_tokens or 0
    self.total_tokens["input"] += inp
    self.total_tokens["output"] += out
    self.phase_input_tokens[self.phase_name] = (
        self.phase_input_tokens.get(self.phase_name, 0) + inp)
    details = getattr(reply.usage, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) or 0
    self.total_tokens["cache_read"] += cached
    try:
      await self.session.write_file(
          self.path(TOKEN_LOG_PATH),
          json.dumps({
              "ts": time.time(), "phase": self.phase_name, "model": MODEL,
              "input": inp, "output": out, "cache_read": cached,
              "cum_input": self.total_tokens["input"],
              "cum_output": self.total_tokens["output"],
              "calls": self.model_calls}) + "\n",
          append=True)
    except Exception:
      pass  # telemetry must never break the run
    await self.report(reply)
    frac = self.input_fraction()
    for pct in (70, 90):
      if frac >= pct / 100 and pct not in self._soft_warned:
        self._soft_warned.add(pct)
        self._pending_soft = pct
    if (self.input_token_cap
        and self.total_tokens["input"] >= self.input_token_cap) or (
        self.output_token_cap
        and self.total_tokens["output"] >= self.output_token_cap):
      self.cap_exceeded = True
      self.cap_reason = (
          f"input {self.total_tokens['input']}/{self.input_token_cap}, "
          f"output {self.total_tokens['output']}/{self.output_token_cap}")

  async def report(self, reply: Reply) -> None:
    """Reports token usage from `reply` to the evaluator session if present.

    Args:
      reply: Completed `Reply` whose `usage` should be reported.
    """
    usage = reply.usage
    if usage is None:
      return
    cached = (
        getattr(
            getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0
        )
        or 0
    )
    await self.session.usage(
        MODEL, usage.prompt_tokens or 0, usage.completion_tokens or 0, cached
    )

  async def run_tool(self, name: str, args: dict[str, Any]) -> str:
    """Dispatches a tool call by `name` and returns its clipped text output.

    Args:
      name: Tool function name (`bash`, `read_file`, `write_file`, `edit_file`,
        `mcp_find`, `mcp_call`, or a direct MCP tool name).
      args: Parsed tool arguments dictionary.

    Returns:
      The tool output or error string.
    """
    await self.session.log(f"{name} {json.dumps(args)[:400]}")
    # Phase tool gating: planner/verifier get no write tools at all, and
    # mutating-named MCP tools are refused in read-only phases.
    if self.allowed_tools is not None and name in BUILTIN_TOOLS \
        and name not in self.allowed_tools:
      return f"error: {name} is not available in the {self.phase_name} phase"
    if self.read_only_mcp:
      target = str(args.get("tool", name)) if name == "mcp_call" else name
      if (name in self.mcp or name == "mcp_call") and MUTATING_MCP.search(target):
        return (
            f"error: {target} looks mutating and this is a read-only phase; "
            "use a list/read/search/get tool instead"
        )
    try:
      if name == "mcp_call":
        name, args = str(args.get("tool", "")), args.get("arguments") or {}
        args = json.loads(args) if isinstance(args, str) else args
        if name not in self.mcp:
          return f"error: no tool named {name!r}; use mcp_find"
      if name in self.mcp:
        server, t = self.mcp[name]
        return clip(await server.call(t["name"], args))
      if name == "mcp_find":
        return self.find_mcp(str(args.get("query", "")))
      handler = {
          "bash": self.bash,
          "read_file": self.read_file,
          "write_file": self.write_file,
          "edit_file": self.edit_file,
      }.get(name)
      return (
          clip(await handler(**args))
          if handler
          else f"error: there is no tool named {name}"
      )
    except taskbridge.TaskError as exc:
      return f"error: {exc}"
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  def path(self, path: str) -> str:
    """Resolves `path` relative to `self.session.workdir` if not absolute.

    Args:
      path: Absolute or workdir-relative file path.

    Returns:
      The resolved container path string.
    """
    return (
        path
        if path.startswith("/")
        else posixpath.join(self.session.workdir, path)
    )

  async def bash(self, command: str, timeout_sec: int = 120) -> str:
    """Executes `command` with bash in the task container.

    Args:
      command: Shell command string to run.
      timeout_sec: Timeout in seconds, cut to end before the time kept for the
        final summary.

    Returns:
      Formatted exit code and command output string.
    """
    cap = int(self.session.limits.get("exec_timeout_sec") or 600)
    left = self.session.time_left()
    if left is not None:
      cap = min(cap, max(1, int(left - self.phase_stop_at - 5)))
    result = await self.session.exec(
        command, taskbridge.positive_int(timeout_sec, 120, cap)
    )
    note = " (timed out)" if result.get("timed_out") else ""
    return (
        "exit code"
        f" {result['exit_code']}{note}\n{result['output'] or '(no output)'}"
    )

  async def read_file(self, path: str) -> str:
    """Reads a UTF-8 text file from `path` in the task container.

    Args:
      path: File path inside the task container.

    Returns:
      Decoded file contents, or a notice if the file is binary or empty.
    """
    data = await self.session.read_file(self.path(path))
    if b"\0" in data[:8192]:
      return (
          f"{path} is a binary file ({len(data)} bytes); inspect it with bash"
          " (python3, unzip -l, ...)"
      )
    return data.decode("utf-8", "replace") or "(empty file)"

  async def write_file(
      self, path: str, content: str, append: bool = False
  ) -> str:
    """Writes or appends `content` to `path` in the task container.

    Args:
      path: Destination file path inside the task container.
      content: Text content to write.
      append: Whether to append to the file instead of overwriting.

    Returns:
      Confirmation string with the resulting file size in bytes.
    """
    size = await self.session.write_file(
        self.path(path), content, append=bool(append)
    )
    return f"{path} now holds {size} bytes"

  async def edit_file(
      self, path: str, old_text: str, new_text: str, replace_all: bool = False
  ) -> str:
    """Replaces `old_text` with `new_text` in `path` inside the task container.

    Args:
      path: Target file path inside the task container.
      old_text: Substring to search for.
      new_text: Replacement string.
      replace_all: Whether to replace all occurrences instead of requiring one.

    Returns:
      Confirmation string or an error message if `old_text` is missing or
      ambiguous.
    """
    text = (await self.session.read_file(self.path(path))).decode("utf-8")
    count = text.count(old_text) if old_text else 0
    if count == 0:
      return f"error: old_text was not found in {path}"
    if count > 1 and not replace_all:
      return (
          f"error: old_text occurs {count} times in {path}; add context to make"
          " it unique, or set replace_all"
      )
    await self.session.write_file(
        self.path(path),
        text.replace(old_text, new_text, -1 if replace_all else 1),
    )
    return f"replaced {count if replace_all else 1} occurrence(s) in {path}"

  def unread(self) -> list[dict[str, Any]]:
    """Returns tool result messages appended after the last assistant turn.

    Returns:
      List of unread `"tool"` role message dictionaries.
    """
    last = max(
        (n for n, m in enumerate(self.messages) if m["role"] == "assistant"),
        default=0,
    )
    return [m for m in self.messages[last:] if m["role"] == "tool"]

  async def compact(self, force: bool = False) -> bool:
    """Compacts conversation history without modifying unread tool results.

    First truncates older read tool outputs (keeping `KEEP_RECENT_RESULTS`
    unless `force` is `True`). If that is insufficient, summarizes older turns
    via a model call. Claude's thinking blocks stay on the kept turns: a block's
    signature does not depend on the turns before it, and Claude refuses a tool
    loop whose newest turn lost its block.

    Args:
      force: Whether compaction was triggered by a context-full error.

    Returns:
      `True` if any tool results were truncated or turns were summarized.
    """
    unread = {id(m) for m in self.unread()}
    results = [
        (n, m) for n, m in enumerate(self.messages) if m["role"] == "tool"
    ]
    # with `force`, the endpoint's own count of the prompt wins when it is
    # larger: the estimate can run low
    cuts, size = [], max(
        self.estimate_prompt_tokens(), self.prompt_tokens if force else 0
    )
    for n, m in results if force else results[:-KEEP_RECENT_RESULTS]:
      if force and self.context_window and size <= self.compact_at():
        break
      if len(m["content"]) > 600 and id(m) not in unread:
        size -= (len(m["content"]) - 400) // 4
        m["content"] = (
            m["content"][:400]
            + "\n[... removed to save context; run the tool again if needed"
            " ...]"
        )
        cuts.append(n)
    if cuts:
      await self.session.log(f"context: cut {len(cuts)} old tool results")
      self.prompt_tokens = self.estimate_prompt_tokens()
      if (
          not force
          or not self.context_window
          or self.prompt_tokens <= self.compact_at()
      ):
        return True
    cut = len(self.messages) - 6
    # the kept turns must not start with tool results whose call was replaced by
    # the notes
    while cut > 3 and self.messages[cut]["role"] == "tool":
      cut -= 1
    if cut < 10:  # too few turns to be worth a notes call
      return bool(cuts)
    try:
      notes = await self.stream(
          self.messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}],
          "none",
          self.phase_stop_at,
      )
    except (openai.APIError, StreamCut, asyncio.TimeoutError) as exc:
      await self.session.log(
          f"context: notes failed ({str(exc)[:200] or 'out of time'})"
      )
      return bool(cuts)
    await self.report(notes)
    if notes.finish is None:
      await self.session.log(
          "context: the notes were cut short, so the turns are kept"
      )
      return bool(cuts)
    text = visible(notes.text)
    if not text:
      await self.session.log(
          "context: the notes came back empty, so the turns are kept"
      )
      return bool(cuts)
    if notes.finish == "length":
      text += "\n[the notes were cut off at the output limit]"
    self.messages = (
        self.messages[:2]
        + [{
            "role": "user",
            "content": (
                "Your notes on the work so far (earlier "
                "turns were removed to save context):\n"
                + text
            ),
        }]
        + self.messages[cut:]
    )
    await self.session.log(f"context: replaced {cut - 2} messages with notes")
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True

  def cut_unread(self) -> bool:
    """Truncates unread tool results as a last resort when context is full.

    Clips each unread tool output exceeding `2 * UNREAD_KEEP` to an equal share
    of the remaining context window (or halves it when the window size is
    unknown).

    Returns:
      `True` if at least one unread tool result was shortened, else `False`.
    """
    unread = [m for m in self.unread() if len(m["content"]) > 2 * UNREAD_KEEP]
    if not unread:
      return False
    share = None
    if self.context_window:
      rest = (
          self.estimate_prompt_tokens()
          - sum(len(m["content"]) for m in unread) // 4
      )
      share = (self.compact_at() - rest) * 4 // len(unread)
    for m in unread:
      size = len(m["content"])
      # a share within 100 characters of the size would barely shrink it
      keep = size // 2 if share is None or share >= size - 100 else share
      m["content"] = clip(m["content"], max(UNREAD_KEEP, keep))
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True


def _is_pass(verdict: str) -> bool:
  """True when a verifier reply names no issues (PASS or empty)."""
  return verdict.strip("*_. \r\n\t").upper() in ("", "PASS")


def _clamp(value: float, low: float, high: float) -> float:
  return max(low, min(high, value))


# A path-like token: optional directories, a filename with an extension.
_PATH_TOKEN = re.compile(r"[\w.\-]+(?:/[\w.\-]+)*\.[A-Za-z0-9]{1,8}\b")


def _deliverable_paths(plan: str) -> list[str]:
  """Extracts deliverable paths from the plan's Deliverables section.

  Backticked paths are authoritative (the planner prompt asks for them);
  bare path-like tokens are a fallback for plans that ignore the format.
  Input-looking paths are not filtered by name -- the section is supposed
  to list graded files only -- but the harness's own ledger directory and
  URLs never count. Generic: no task-specific names.
  """
  section = plan
  match = re.search(r"^#{1,3}\s*\**Deliverables?\**\s*:?\s*$(.*?)(?=^#{1,3}\s|\Z)", plan,
                    re.M | re.S)
  if match:
    section = match.group(1)
  candidates = re.findall(r"`([^`\s]+)`", section)
  if not candidates:
    candidates = _PATH_TOKEN.findall(section)
  if not candidates:
    # Run #22: plan had no parseable Deliverables section -> [] -> gate
    # disabled, scripts-only zip graded 0. Fall back to whole plan.
    candidates = re.findall(r"`([^`\s]+\.(?:xlsx|xls|csv|pdf|docx|md|dxf|zip))`", plan)
    candidates += _PATH_TOKEN.findall(plan)
  paths: list[str] = []
  for cand in candidates:
    cand = cand.strip(";:()[]<>\"'").rstrip(".,")
    if (not cand or "://" in cand or cand.startswith(LEDGER_DIR)
            or "/.ledger-verify/" in cand or cand in paths):
      continue
    if "/" in cand or "." in cand.rsplit("/", 1)[-1]:
      paths.append(cand)
  return paths[:20]


async def _snapshot_files(session: taskbridge.Session) -> dict[str, str]:
  """Maps workdir files (outside the ledger dir) to "size mtime" stamps."""
  try:
    result = await session.exec(
        "find " + shlex.quote(session.workdir)
        + " -type f -not -path '*/" + LEDGER_DIR + "/*'"
        + " -printf '%p\\t%s\\t%T@\\n' 2>/dev/null | head -n 20000",
        60,
    )
  except Exception:
    return {}
  snapshot: dict[str, str] = {}
  for line in (result.get("output") or "").splitlines():
    parts = line.rsplit("\t", 2)
    if len(parts) == 3:
      snapshot[parts[0]] = parts[1] + " " + parts[2]
  return snapshot


async def _missing_deliverables(
    agent: Agent, paths: list[str]
) -> list[str]:
  """Returns planned deliverable paths that do not exist or are empty."""
  if not paths:
    return []
  checks = "; ".join(
      "test -s " + shlex.quote(agent.path(p))
      + " || printf '%s\\n' " + shlex.quote(p)
      for p in paths
  )
  try:
    result = await agent.session.exec(checks, 60)
  except Exception:
    return []  # a failed check must not invent missing files
  missing = [line.strip() for line in
             (result.get("output") or "").splitlines() if line.strip()]
  planned_names = {p.rsplit("/", 1)[-1] for p in paths
                   if not p.lower().endswith(".zip")}
  for zp in paths:
    if zp.lower().endswith(".zip") and zp not in missing:
      try:
        r = await agent.session.exec(
            "python3 -c " + shlex.quote(
                "import sys,zipfile,os;print(chr(10).join("
                "os.path.basename(n) for n in "
                "zipfile.ZipFile(sys.argv[1]).namelist()))")
            + " " + shlex.quote(agent.path(zp)), 60)
        names = set((r.get("output") or "").split())
      except Exception:
        names = set()
      missing = [m for m in missing if m.rsplit("/",1)[-1] not in names]
      lacking = sorted(planned_names - names)
      if lacking:
        missing.append(zp + " (zip lacks planned deliverables: "
                       + ", ".join(lacking) + ")")
      elif not planned_names and names and not any(
          n.lower().endswith((".xlsx", ".xls", ".csv", ".pdf", ".docx",
                              ".dxf", ".dwg", ".md", ".txt", ".pptx"))
          for n in names):
        # Run #21 pattern, plan named only the zip: scripts/JSON inside
        # is not a deliverable, however complete the calculations are.
        missing.append(zp + " (zip contains only scripts/data, no "
                       "deliverable document: "
                       + ", ".join(sorted(names)[:8]) + ")")
  return missing


# Runs in task container: argv = planned paths. Prints one problem per line:
# placeholder text in text deliverables, unparseable pdf/office/zip.
_GATE_SCRIPT = r"""
import os, re, sys, zipfile
bad = re.compile(r"\b(TODO|TBD|lorem ipsum|placeholder)\b", re.I)
for path in sys.argv[1:]:
    if not (os.path.isfile(path) and os.path.getsize(path) > 0):
        continue  # missing/empty already reported by _missing_deliverables
    low = path.lower()
    try:
        if low.endswith((".zip", ".xlsx", ".xlsm", ".docx", ".pptx")):
            zipfile.ZipFile(path).testzip()
        elif low.endswith(".pdf"):
            with open(path, "rb") as f:
                if not f.read(5).startswith(b"%PDF"):
                    print(path + " (not a parseable PDF)")
        elif low.endswith((".md", ".txt", ".csv", ".json")):
            with open(path, "rb") as f:
                text = f.read(2_000_000).decode("utf-8", "ignore")
            m = bad.search(text)
            if m:
                print(path + " (placeholder text: " + m.group(0) + ")")
    except Exception as exc:
        print(path + " (unparseable: " + type(exc).__name__ + ")")
"""


async def _deliverable_problems(agent: Agent, paths: list[str]) -> list[str]:
  """Missing/empty (existing gate) + placeholder/unparseable deliverables."""
  problems = await _missing_deliverables(agent, paths)
  if not paths:
    return problems
  try:
    result = await agent.session.exec(
        "python3 -c " + shlex.quote(_GATE_SCRIPT) + " "
        + " ".join(shlex.quote(agent.path(p)) for p in paths), 60)
    for line in (result.get("output") or "").splitlines():
      line = line.strip()
      if line:
        # report with the planned (relative) name where possible
        for planned in paths:
          if line.startswith(agent.path(planned)):
            line = planned + line[len(agent.path(planned)):]
            break
        if line not in problems:
          problems.append(line)
  except Exception:
    pass  # a failed gate must not invent problems
  return problems


def _zip_deliverable_paths(task: str, deliverables: list[str]) -> list[str]:
  """Zip paths named as deliverables in the plan or task text. Generic."""
  paths: list[str] = []
  candidates = list(deliverables)
  candidates += re.findall(r"`([^`\s]+\.zip)`", task)
  candidates += re.findall(r"(?<![\w/.-])((?:[\w.-]+/)+[\w.-]+\.zip)\b", task)
  for cand in candidates:
    cand = cand.strip(";:()[]<>\"'").rstrip(".,")
    if cand.lower().endswith(".zip") and "://" not in cand \
        and cand not in paths:
      paths.append(cand)
  return paths[:5]


# Runs inside the task container. Args: zip path, force flag, workdir,
# planned deliverables (JSON), files changed since before the worker (JSON).
# Candidate contents, in order: files already under the zip's own directory
# (the usual output/ layout), else planned non-zip deliverables, else files
# the worker changed. Never zips the ledger dir or the zip itself.
_ZIP_SCRIPT = r"""
import json, os, sys, zipfile
zip_path, force, workdir = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
planned, changed = json.loads(sys.argv[4]), json.loads(sys.argv[5])
planned_names = {os.path.basename(p) for p in planned}
existing_names = set()
if os.path.isfile(zip_path) and os.path.getsize(zip_path) > 0:
    try:
        existing_names = {os.path.basename(n)
                          for n in zipfile.ZipFile(zip_path).namelist()}
    except Exception:
        existing_names = set()
if existing_names and not force:
    deliverableish = any(n.lower().endswith(
        (".xlsx", ".xls", ".csv", ".pdf", ".docx", ".dxf", ".dwg",
         ".md", ".txt", ".pptx")) for n in existing_names)
    if planned_names <= existing_names and (planned_names or deliverableish):
        print("EXISTS"); sys.exit(0)
    # Run #21: worker zipped only scripts/JSON, no planned deliverables.
    # Fall through and repackage from planned files if they exist.
parent = os.path.dirname(zip_path) or workdir
def usable(p):
    return (os.path.isfile(p) and os.path.getsize(p) > 0
            and os.path.abspath(p) != os.path.abspath(zip_path)
            and "/.ledger-verify/" not in p)
contents = [p for p in planned if usable(p)]
if not contents and os.path.abspath(parent) != os.path.abspath(workdir):
    for root, dirs, files in os.walk(parent):
        dirs[:] = [d for d in dirs if d != ".ledger-verify"]
        contents += [os.path.join(root, f) for f in sorted(files)]
    contents = [p for p in contents if usable(p)
                and not p.lower().endswith((".py", ".zip", ".pyc"))]
if not contents:
    contents = [p for p in changed if usable(p)]
contents = contents[:200]
if not contents:
    print("EMPTY"); sys.exit(0)
# Never degrade: if the existing zip already covers more planned
# deliverables than the loose files we would repackage from (e.g. the
# worker put correct deliverables only inside the zip and a fix round
# forced a repackage), keep the existing zip untouched.
new_names = {os.path.basename(p) for p in contents}
if existing_names and planned_names:
    if len(planned_names & existing_names) > len(planned_names & new_names) \
            and planned_names & existing_names:
        print("KEEP existing covers "
              + ",".join(sorted(planned_names & existing_names)))
        sys.exit(0)
elif existing_names and not planned_names:
    exts = (".xlsx", ".xls", ".csv", ".pdf", ".docx", ".dxf", ".dwg",
            ".md", ".txt", ".pptx")
    if any(n.lower().endswith(exts) for n in existing_names) and not any(
            n.lower().endswith(exts) for n in new_names):
        print("KEEP existing has deliverable documents")
        sys.exit(0)
os.makedirs(parent, exist_ok=True)
tmp = zip_path + ".tmp-ledger-verify"
seen = set()
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in contents:
        arc = os.path.relpath(p, parent)
        if arc.startswith(".."):
            arc = os.path.basename(p)
        if arc in seen:
            arc = os.path.basename(os.path.dirname(p)) + "/" + arc
        seen.add(arc)
        z.write(p, arc)
os.replace(tmp, zip_path)
print("CREATED " + ",".join(sorted(seen)))
"""


async def _ensure_zip_deliverables(
    agent: Agent, zip_paths: list[str], deliverables: list[str],
    before: dict[str, str], force: set[str] | None = None,
) -> list[str]:
  """Deterministically creates any missing zip deliverable.

  Runs #17-19 (Dec 16, 2026) all scored 0.000 with no submission.zip
  collected, although the workers ran 2+ hours: packaging was left to the
  model and, under 429 retries, never happened. Zipping is mechanical, so
  the harness does it -- before the verifier (so it checks the real
  artifact) and again after any fix round (so contents are not stale).
  Returns the zip paths this call created.
  """
  if not zip_paths:
    return []
  after = await _snapshot_files(agent.session)
  changed = [p for p, stamp in after.items() if before.get(p) != stamp]
  planned = [agent.path(p) for p in deliverables
             if not p.lower().endswith(".zip")]
  created: list[str] = []
  for zip_path in zip_paths:
    cmd = "python3 -c " + shlex.quote(_ZIP_SCRIPT) + " " + " ".join(
        shlex.quote(a) for a in (
            agent.path(zip_path),
            "1" if force and zip_path in force else "0",
            agent.session.workdir,
            json.dumps(planned),
            json.dumps(changed),
        ))
    try:
      result = await agent.session.exec(cmd, 120)
      out = (result.get("output") or "").strip()
    except Exception as exc:
      await agent.session.log(f"zip deliverable {zip_path}: failed {exc}")
      continue
    await agent.session.log(f"zip deliverable {zip_path}: {out[:500]}")
    if out.startswith("CREATED"):
      created.append(zip_path)
  return created



async def _task_file_deliverables(agent: Agent, task: str) -> list[str]:
  """Extract required deliverable filenames from task.md in workdir.

  Runs #21-23: planner returned ~122 chars, planned deliverables [],
  worker coded engines and zipped scripts. Required inner filenames
  live in task.md, which only the model read. Harness reads it
  deterministically (generic: any task.md, no task-specific names),
  taking backticked filenames with deliverable extensions, excluding
  input-looking paths under project/ and source docs.
  """
  texts = [task]
  try:
    r = await agent.session.exec(
        "find " + shlex.quote(agent.session.workdir)
        + " -maxdepth 3 -name task.md -type f 2>/dev/null | head -5", 60)
    for path in (r.get("output") or "").splitlines():
      path = path.strip()
      if path:
        rr = await agent.session.exec(
            "head -c 60000 " + shlex.quote(path), 60)
        texts.append(rr.get("output") or "")
  except Exception:
    pass
  exts = r"(?:xlsx|xls|csv|pdf|docx|pptx|md|txt|dxf|zip|json)"
  out: list[str] = []
  for text in texts:
    cands = re.findall(r"`([^`\s]+\." + exts + r")`", text)
    # Runs #57-59: planner produced no plan and task text named the
    # deliverable unbackticked, so extraction returned [] and every
    # gate no-opped. Also take unbackticked paths/filenames on lines
    # that talk about delivering/outputting/submitting a file.
    for line in text.splitlines():
      if re.search(r"deliver|output|submit|save|create|produce|filed|"
                   r"package|memo|report|write", line, re.I):
        cands += re.findall(
            r"(?<![\w/.-])((?:[\w.-]+/)*[\w][\w.-]*\." + exts + r")\b",
            line)
    for cand in cands:
      cand = cand.strip(";:()[]<>\"'").rstrip(".,")
      low = cand.lower()
      if ("/project/" in low or low.startswith("project/")
              or "task.md" in low or "://" in cand):
        continue
      if cand not in out:
        out.append(cand)
  return out[:20]


async def solve(session: taskbridge.Session) -> str:
  """Runs plan -> work -> verify -> fix on `session`; returns the summary.

  Time budgeting is by share of the task's total time (see PLAN_STOP_SHARE
  etc.), with per-phase elapsed caps so an early-finishing worker does not
  hand the verifier an unbounded window to burn tokens in. Generic
  short-task heuristic (no task-specific branching): a task with at most
  10 minutes total, or a short instruction (<=300 chars, no MCP servers)
  with at most 30 minutes, runs as a single worker phase -- three phases
  cannot pay for themselves there, and a smoke task must finish fast.
  """
  print(
      f"task: workdir {session.workdir}, model {MODEL},"
      f" {len(session.mcp_servers)} MCP server(s)",
      file=sys.stderr,
  )
  agent = Agent(session)
  await agent.prepare()
  task = session.instruction
  total = session.time_left()
  if total is None:
    budget = session.limits.get("agent_timeout_sec")
    total = float(budget) if isinstance(budget, (int, float)) and budget else None
  single_phase = total is not None and (
      total <= 600
      or (len(task) <= 300 and not session.mcp_servers and total <= 1800)
  )
  await session.log(
      f"ledger-verify: total={total}s single_phase={single_phase} "
      f"instruction_chars={len(task)}"
  )
  if single_phase:
    return await agent.run_phase(
        "worker", WORKER, task, None,
        stop_at=agent.finish_margin, wrap_sec=agent.finish_margin,
        final=True,
    ) or session.final_message

  wrap = 180.0 if total is None else _clamp(total * 0.02, 20, 180)
  min_step = 120.0 if total is None else _clamp(total * 0.01, 30, 120)

  def share(frac: float) -> float:
    return 0.0 if total is None else total * frac

  def cap(frac: float, low: float, high: float) -> float:
    return high if total is None else _clamp(total * frac, low, high)

  # (A) Recon + plan, read-only.
  plan = ""
  left = session.time_left()
  if left is None or left > share(PLAN_STOP_SHARE) + min_step:
    plan = await agent.run_phase(
        "planner", PLANNER, task, {"bash", "read_file", "mcp"},
        stop_at=share(PLAN_STOP_SHARE), wrap_sec=wrap,
        max_elapsed=cap(0.05, 240, 900),
    )
  if len(plan) < 500 or not _deliverable_paths(plan):
    await session.log(f"plan too thin ({len(plan)} chars); retrying planner")
    retry = await agent.run_phase(
        "planner", PLANNER,
        task + "\n\nHARNESS: your previous plan was missing/too short. "
        "Reply ONLY with the full plan in the exact required format, "
        "starting with ## Deliverables listing every graded file path "
        "in backticks, copied exactly from task.md.",
        {"bash", "read_file", "mcp"},
        stop_at=share(PLAN_STOP_SHARE), wrap_sec=wrap,
        max_elapsed=cap(0.05, 240, 900),
    )
    if len(retry) > len(plan):
      plan = retry
  await session.log(f"plan ({len(plan)} chars): {plan[:1000]}")
  # Persist plan + ledger skeleton deterministically, before any model work
  # that could crash: the ledger then exists even if the worker dies early.
  try:
    await session.write_file(
        agent.path(PLAN_PATH), "# Plan\n\n" + (plan or "(planner produced no plan)") + "\n"
    )
    await session.write_file(
        agent.path(LEDGER_PATH),
        "# Evidence ledger\n\n"
        "Every key input: value + unit | source (file, page/sheet/cell) | used in.\n"
        "Assumptions are flagged ASSUMPTION with their basis.\n\n"
        "## Inputs\n\n## Hard-constraint checks\n\n## Assumptions\n",
    )
  except Exception as exc:  # ledger is an aid, never a single point of failure
    await session.log(f"ledger skeleton not written: {exc}")

  # (B) Worker, with the ledger discipline in its prompt.
  deliverables = _deliverable_paths(plan)
  for extra in await _task_file_deliverables(agent, task):
    if extra not in deliverables:
      deliverables.append(extra)
  agent.deliverables = deliverables
  await session.log(f"planned deliverables: {deliverables}")
  before = await _snapshot_files(session)
  zip_paths = _zip_deliverable_paths(task, deliverables)
  agent.zip_paths = zip_paths
  agent.snapshot_before = before
  worker_user = task
  worker_user += (
      "\n\n## HARNESS-ENFORCED DELIVERABLES (create these FIRST, "
      "within your first 3 tool calls, skeleton with real structure, "
      "before reading sources in depth or any calculation engine; "
      "scripts alone score 0; fill the skeleton in as you learn):\n"
      + ("\n".join("- `" + d + "`" for d in deliverables) if deliverables
         else "- (harness could not extract paths: derive the exact "
              "deliverable path(s)/format from the task text above and "
              "create the skeleton(s) first anyway)"))
  if plan:
    worker_user += f"\n\n## Plan (correct it where the files show it is wrong)\n{plan}"
  summary = await agent.run_phase(
      "worker", WORKER, worker_user, None,
      stop_at=share(WORK_STOP_SHARE), wrap_sec=wrap, final=True,
      max_elapsed=cap(0.25, 600, 3600),
  )
  worker_messages = agent.messages

  # (B2) Harness-enforced deliverable existence. Run #10's worker spent its
  # phase re-reading sources and ended with no deliverable files at all,
  # despite "skeleton first" in the prompt; an empty artifact scores 0 and
  # is refused outright. So: check the planned paths on disk (or, when the
  # plan named none, that any file outside the ledger changed), and send
  # the worker back -- same conversation, skeleton-first order -- until
  # gradeable files exist or the worker's time share runs out.
  created_zips = await _ensure_zip_deliverables(
      agent, zip_paths, deliverables, before)
  for nudge in range(MAX_DELIVERABLE_NUDGES):
    if agent.cap_exceeded:
      await session.log("token cap hit; skipping deliverable nudges")
      break
    missing = await _deliverable_problems(agent, deliverables)
    if not deliverables:
      after = await _snapshot_files(session)
      changed = [p for p, stamp in after.items() if before.get(p) != stamp]
      missing = [] if changed else ["(no deliverable file was created)"]
    if not missing:
      break
    left = session.time_left()
    if left is not None and left <= share(VERIFY_STOP_SHARE) + min_step:
      await session.log(
          f"deliverables still missing {missing}; no worker time left")
      break
    await session.log(
        f"deliverable check {nudge + 1}: missing {missing}; "
        "sending worker back")
    summary = await agent.run_phase(
        "packaging", WORKER,
        "HARNESS PACKAGING GATE (reserved budget, before verifier/fix): "
        "the deliverable file(s) below do not exist yet "
        "(or are empty), so there is currently nothing to grade:\n"
        + "\n".join("- " + p for p in missing)
        + "\nStop reading sources. Your first actions now must create "
        "every missing deliverable at its exact path, in its exact "
        "format, with real structure (copy the task's template first if "
        "one exists), before any further calculation or reading. Then "
        "fill them in from the plan and ledger, re-open each one to "
        "confirm it parses and is non-empty, and only then reply with "
        "your summary. If a path above is wrong against the task text, "
        "create the file at the task's path instead and note the "
        "correction in the ledger. Task text for exact paths:\n"
        + task[:6000],
        None, stop_at=share(WORK_STOP_SHARE), wrap_sec=wrap,
        max_elapsed=cap(0.05, 300, 900),
        final=True, messages=worker_messages,
    ) or summary
    worker_messages = agent.messages

  # (B3) Packaging is mechanical: re-check after any nudge round, which
  # may have created the loose deliverables a bad zip was missing.
  created_zips += await _ensure_zip_deliverables(
      agent, zip_paths, deliverables, before)

  # (C) Independent verifier (fresh conversation) + fix rounds.
  fixed_any = False
  for round_no in range(MAX_FIX_ROUNDS):
    if agent.cap_exceeded:
      await session.log("token cap hit; skipping verifier/fix rounds")
      break
    if agent.input_fraction() >= 0.90:
      await session.log(
          "90% token cap used; verifier skipped, deliverable gate only")
      break
    left = session.time_left()
    if left is not None and left <= wrap + min_step:
      break
    verify_stop = max(wrap, share(VERIFY_STOP_SHARE if round_no == 0 else VERIFY2_STOP_SHARE))
    if left is not None and left <= verify_stop + min_step:
      verify_stop = max(wrap, left - min_step - wrap)
      if left <= verify_stop + min_step:
        break
    verdict = await agent.run_phase(
        "verifier", VERIFIER,
        f"## Task\n{task}\n\n## Plan\n{plan or '(no plan)'}\n\n"
        f"## Worker's summary (do not trust it; check the files)\n{summary}",
        {"bash", "read_file", "mcp"},
        stop_at=verify_stop, wrap_sec=wrap,
        max_elapsed=cap(0.04, 300, 900),
    )
    await session.log(
        f"verifier round {round_no + 1}: {verdict[:1000]} "
        f"tokens so far {agent.total_tokens}"
    )
    if _is_pass(verdict):
      break
    if agent.input_fraction() >= 0.90:
      await session.log(
          "90% token cap used; fix skipped, packaging/gate only")
      break
    left = session.time_left()
    if left is not None and left <= wrap + min_step:
      break
    fix_stop = wrap if round_no == MAX_FIX_ROUNDS - 1 else max(wrap, share(FIX1_STOP_SHARE))
    fixed = await agent.run_phase(
        "fix", WORKER,
        "An independent verifier checked your deliverables against the task "
        f"and found these issues:\n\n{verdict}\n\n"
        "Fix every issue (hard-constraint failures first), update the "
        f"evidence ledger ({LEDGER_PATH}), re-open the changed deliverables "
        "to confirm the fix, then reply with your updated summary.",
        None, stop_at=fix_stop, wrap_sec=wrap,
        max_elapsed=cap(0.07, 300, 1500),
        final=True, messages=worker_messages,
    )
    worker_messages = agent.messages
    summary = fixed or summary
    fixed_any = True
  # A fix round may have changed files inside a zip; repackage zips we
  # created, and any zip at all if a fix ran (stale contents grade worse
  # than a rebuilt archive).
  if zip_paths and (created_zips or fixed_any):
    await _ensure_zip_deliverables(
        agent, zip_paths, deliverables, before,
        force=set(zip_paths) if fixed_any else set(created_zips))
  # Deterministic final gate + disclosure, cap or not.
  problems = await _deliverable_problems(agent, deliverables)
  if problems:
    note = ("[Harness deliverable gate: unresolved problems: "
            + "; ".join(problems) + "]")
    summary = (summary + "\n\n" + note) if summary else note
    session.final_message = summary
  await session.log(
      f"ledger-verify done: tokens {agent.total_tokens} "
      f"calls={agent.model_calls} cap_exceeded={agent.cap_exceeded} "
      f"phase_input={agent.phase_input_tokens}")
  return summary or session.final_message

if __name__ == "__main__":
  taskbridge.run(solve)
