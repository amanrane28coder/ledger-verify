"""Mock tests for ledger-verify: fake OpenAI-compatible endpoint + fake session.

No Docker, no API keys, no network beyond localhost. Run:
    python tests/test_harness.py
Proves: plan -> work -> verify(issues) -> fix -> verify(PASS) flow,
verify(PASS) stopping without a fix round, single-phase smoke behaviour,
and read-only phase tool gating.
"""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import zipfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# --- fake model endpoint -------------------------------------------------
STATE = {"counts": {}, "phases": [], "scenario": "fix"}


def phase_of(messages):
    system = messages[0]["content"] if messages else ""
    whole = json.dumps(messages)
    if "RECON + PLAN" in system:
        return "planner"
    if "INDEPENDENT VERIFICATION" in system:
        return "verifier"
    if "HARNESS CHECK" in whole:
        return "continuation"
    if "independent verifier checked" in whole:
        return "fix"
    return "worker"


def script(phase, n):
    """Returns (text, tool_call_or_None) for the n-th call in a phase."""
    if phase == "planner":
        if STATE["scenario"] == "zip" and n > 0:
            return ("## Deliverables\n- `output/report.txt` -- text.\n"
                    "- `output/submission.zip` -- zip of report.\n"
                    "## Method\nWrite it."), None
        if n == 0:
            return "", ("bash", {"command": "ls -la"})
        return ("## Deliverables\n- `deliverable.txt` -- text, the answer.\n"
                "## Source inventory\nTask text only.\n"
                "## Hard constraints\nAnswer must be 42.\n"
                "## Method\nWrite it.\n## Verification checks\nRead it back.\n"
                "## Unknowns and assumptions\nNone."), None
    if phase == "worker":
        if STATE["scenario"] == "zip":
            # runs #17-19 failure mode: deliverable written, zip forgotten
            if n == 0:
                return "", ("write_file", {"path": "output/report.txt",
                                            "content": "answer 42\n"})
            return "Delivered output/report.txt.", None
        if STATE["scenario"] == "empty_worker":
            # run #10 failure mode: ends having written no deliverable
            return "I read the sources; deliverable to follow.", None
        if n == 0:
            return "", ("write_file", {"path": "deliverable.txt",
                                        "content": "answer 41\n"})
        if n == 1:
            return "", ("write_file", {
                "path": ".ledger-verify/evidence-ledger.md",
                "content": "# Evidence ledger\n42 | task text | deliverable\n"})
        return "Delivered deliverable.txt: answer 41.", None
    if phase == "continuation":
        if n == 0:
            return "", ("write_file", {"path": "deliverable.txt",
                                        "content": "answer 42\n"})
        return "Delivered deliverable.txt: answer 42.", None
    if phase == "verifier":
        if STATE["scenario"] in ("pass", "empty_worker", "zip"):
            return "PASS", None
        # fix scenario: round 1 finds an issue, round 2 passes
        rounds = STATE["counts"].get("verifier_rounds", 0)
        if n == 0 and rounds == 0:
            return "", ("read_file", {"path": "deliverable.txt"})
        if rounds == 0:
            STATE["counts"]["verifier_rounds"] = 1
            return ("1. deliverable.txt says 41; the task requires 42."), None
        return "PASS", None
    if phase == "fix":
        if n == 0:
            return "", ("edit_file", {"path": "deliverable.txt",
                                       "old_text": "41", "new_text": "42"})
        return "Delivered deliverable.txt: answer 42 (fixed).", None
    raise AssertionError(phase)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if STATE["scenario"] == "fail500":
            STATE["counts"]["fail500"] = STATE["counts"].get("fail500", 0) + 1
            payload = json.dumps({"error": {"message": "boom"}}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        phase = phase_of(body["messages"])
        n = STATE["counts"].get(phase, 0)
        STATE["counts"][phase] = n + 1
        if not STATE["phases"] or STATE["phases"][-1] != phase:
            STATE["phases"].append(phase)
        text, call = script(phase, n)
        # channel: gpt-oss harmony field some endpoints send then refuse echoed
        delta = {"role": "assistant", "content": text or None, "channel": "final"}
        assert all("channel" not in m for m in body["messages"]), "channel echoed back"
        finish = "stop"
        if call:
            delta["tool_calls"] = [{
                "index": 0, "id": f"call_{phase}_{n}", "type": "function",
                "function": {"name": call[0],
                             "arguments": json.dumps(call[1])}}]
            finish = "tool_calls"
        chunk = {"id": "chatcmpl-test", "object": "chat.completion.chunk",
                 "created": 0, "model": body.get("model", "test"),
                 "choices": [{"index": 0, "delta": delta,
                              "finish_reason": finish}]}
        usage = {"id": "chatcmpl-test", "object": "chat.completion.chunk",
                 "created": 0, "model": body.get("model", "test"),
                 "choices": [],
                 "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                           "total_tokens": 120}}
        payload = (f"data: {json.dumps(chunk)}\n\n"
                   f"data: {json.dumps(usage)}\n\n"
                   "data: [DONE]\n\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
os.environ["MODEL_BASE_URL"] = f"http://127.0.0.1:{server.server_port}/v1"
os.environ["MODEL_API_KEY"] = "test-key-not-real"
os.environ["MODEL_NAME"] = "test-model"

import serve  # noqa: E402  (env must be set before import)


# --- fake task session ----------------------------------------------------
class FakeSession:
    def __init__(self, instruction, total_sec):
        self.instruction = instruction
        self.workdir = tempfile.mkdtemp(prefix="ple-test-")
        self.limits = {"agent_timeout_sec": total_sec,
                       "exec_timeout_sec": 600}
        self.mcp_servers = []
        self.final_message = ""
        self._total = total_sec
        self.logs, self.usage_calls = [], []

    def time_left(self):
        return float(self._total)

    async def log(self, text):
        self.logs.append(text)

    async def usage(self, model, inp, out, cached):
        self.usage_calls.append((model, inp, out, cached))

    async def exec(self, command, timeout_sec=120):
        p = subprocess.run(["bash", "-c", command], cwd=self.workdir,
                           capture_output=True, text=True, timeout=timeout_sec)
        return {"exit_code": p.returncode,
                "output": p.stdout + p.stderr, "timed_out": False}

    def _path(self, path):
        return path if path.startswith("/") else os.path.join(self.workdir, path)

    async def read_file(self, path):
        return Path(self._path(path)).read_bytes()

    async def write_file(self, path, data, append=False):
        p = Path(self._path(path))
        p.parent.mkdir(parents=True, exist_ok=True)
        mode = "ab" if append else "wb"
        with open(p, mode) as f:
            f.write(data.encode() if isinstance(data, str) else data)
        return p.stat().st_size


LONG_TASK = ("Produce deliverable.txt containing the answer, which must be "
             "exactly 42, and document your method, sources, units, "
             "assumptions and checks in full professional detail. " * 4)


def reset(scenario):
    STATE.update(counts={}, phases=[], scenario=scenario)


async def test_fix_flow():
    reset("fix")
    s = FakeSession(LONG_TASK, 21600)
    summary = await serve.solve(s)
    assert STATE["phases"] == ["planner", "worker", "verifier", "fix",
                               "verifier"], STATE["phases"]
    assert "42" in summary, summary
    assert Path(s.workdir, "deliverable.txt").read_text() == "answer 42\n"
    assert Path(s.workdir, ".ledger-verify/plan.md").exists()
    assert Path(s.workdir, ".ledger-verify/evidence-ledger.md").exists()
    assert s.usage_calls and all(u[1] == 100 for u in s.usage_calls)
    print("ok fix flow:", STATE["phases"], "| summary:", summary)


async def test_pass_stops():
    reset("pass")
    s = FakeSession(LONG_TASK, 21600)
    # worker writes 41 but verifier passes: harness must not invent a fix round
    summary = await serve.solve(s)
    assert STATE["phases"] == ["planner", "worker", "verifier"], STATE["phases"]
    assert "41" in summary
    print("ok PASS stops, no fix round:", STATE["phases"])


async def test_smoke_single_phase():
    reset("pass")
    s = FakeSession("Write hello.txt containing hello.", 300)
    started = time.monotonic()
    summary = await serve.solve(s)
    elapsed = time.monotonic() - started
    # single worker phase: write, ledger write, summary (scripted worker)
    assert STATE["phases"] == ["worker"], STATE["phases"]
    assert elapsed < 10, elapsed
    print(f"ok smoke single-phase in {elapsed:.2f}s:", summary)


async def test_read_only_gating():
    s = FakeSession(LONG_TASK, 21600)
    agent = serve.Agent(s)
    agent.phase_name = "verifier"
    agent.allowed_tools = {"bash", "read_file", "mcp"}
    agent.read_only_mcp = True
    out = await agent.run_tool("write_file", {"path": "x", "content": "y"})
    assert "not available" in out, out
    out = await agent.run_tool("mcp_call", {"tool": "send_email",
                                            "arguments": {}})
    assert "mutating" in out, out
    assert serve._is_pass("PASS") and serve._is_pass(" **pass.** ")
    assert not serve._is_pass("1. broken")
    print("ok read-only gating + PASS detection")


async def test_empty_worker_sent_back():
    reset("empty_worker")
    s = FakeSession(LONG_TASK, 21600)
    summary = await serve.solve(s)
    # worker wrote nothing -> harness check -> continuation -> verifier PASS
    assert STATE["phases"] == ["planner", "worker", "continuation",
                               "verifier"], STATE["phases"]
    assert Path(s.workdir, "deliverable.txt").read_text() == "answer 42\n"
    assert "42" in summary, summary
    print("ok empty worker sent back:", STATE["phases"])


async def test_deliverable_path_parsing():
    plan = ("## Deliverables\n- `output/submission.zip` -- zip\n"
            "- `/filesystem/deliverables/memo.pdf` -- pdf\n"
            "- `.ledger-verify/plan.md` -- not a deliverable\n"
            "## Source inventory\n- `project/brief.pdf`\n")
    assert serve._deliverable_paths(plan) == [
        "output/submission.zip", "/filesystem/deliverables/memo.pdf"]
    # bare-token fallback when the planner ignores backticks
    assert serve._deliverable_paths(
        "## Deliverables\nWrite report.xlsx and memo.pdf please.\n"
        "## Method\nUse brief.pdf.") == ["report.xlsx", "memo.pdf"]
    assert serve._deliverable_paths("") == []
    print("ok deliverable path parsing")


async def test_missing_zip_created_by_harness():
    reset("zip")
    s = FakeSession(LONG_TASK + " Package as output/submission.zip.", 21600)
    await serve.solve(s)
    zpath = Path(s.workdir, "output/submission.zip")
    assert zpath.exists() and zpath.stat().st_size > 0
    with zipfile.ZipFile(zpath) as z:
        assert z.namelist() == ["report.txt"], z.namelist()
        assert z.read("report.txt") == b"answer 42\n"
    assert serve._zip_deliverable_paths(
        "write output/submission.zip please", []) == ["output/submission.zip"]
    print("ok missing zip created by harness:", zpath.stat().st_size, "bytes")


def cap_env(**kw):
    old = {k: os.environ.get(k) for k in kw}
    os.environ.update(kw)
    return old


def restore_env(old):
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


async def test_token_cap_kill_switch_mock_run():
    # Mock run proving cap triggers: 100 input tokens/call, cap 1400,
    # phase shares opened to 1.0 to isolate the global hard cap.
    reset("pass")
    old = cap_env(PLE_INPUT_TOKEN_CAP="1400",
                  PLE_PHASE_INPUT_SHARES="planner:1,worker:1,verifier:1,fix:1")
    try:
        s = FakeSession(LONG_TASK, 21600)
        summary = await serve.solve(s)
    finally:
        restore_env(old)
    assert STATE["phases"] == ["planner", "worker"], STATE["phases"]
    assert "token cap" in summary.lower(), summary
    assert any("TOKEN_CAP_KILL" in log for log in s.logs), s.logs
    assert Path(s.workdir, "deliverable.txt").exists()  # partial packaged
    log = Path(s.workdir, ".ledger-verify/token-log.jsonl")
    assert log.exists() and len(log.read_text().splitlines()) >= 3
    print("ok token-cap kill-switch mock run:", STATE["phases"],
          "| calls:", sum(STATE["counts"].values()))


async def test_phase_share_and_pre_post_cap():
    old = cap_env(PLE_INPUT_TOKEN_CAP="10000")  # planner share 5% = 500
    try:
        s = FakeSession(LONG_TASK, 21600)
        agent = serve.Agent(s)
        agent.phase_name = "planner"
        agent.messages = [{"role": "user", "content": "hi"}]
        agent.phase_input_tokens["planner"] = 499
        try:
            agent.check_token_budget()
            raise AssertionError("phase share not enforced")
        except serve.PhaseTokenBudgetExceeded:
            pass
        # fix is governed only by global cap (rollover guarantee)
        agent.phase_name = "fix"
        agent.phase_input_tokens["fix"] = 9000
        agent.check_token_budget()
        # post-call crossing sets cap_exceeded in record()
        agent.phase_name = "worker"
        agent.total_tokens["input"] = 9950
        reply = serve.Reply()
        reply.usage = type("U", (), {"prompt_tokens": 100,
                                     "completion_tokens": 5,
                                     "prompt_tokens_details": None})()
        await agent.record(reply)
        assert agent.cap_exceeded and agent.total_tokens["input"] == 10050
        try:
            agent.check_token_budget()
            raise AssertionError("cap not enforced pre-call")
        except serve.TokenCapExceeded:
            pass
    finally:
        restore_env(old)
    print("ok phase share rollover + pre/post-call cap")


async def test_placeholder_and_parse_gate():
    s = FakeSession(LONG_TASK, 21600)
    agent = serve.Agent(s)
    Path(s.workdir, "memo.md").write_text("TODO: fill this in\n")
    Path(s.workdir, "report.pdf").write_bytes(b"not a pdf at all")
    Path(s.workdir, "good.txt").write_text("answer 42\n")
    problems = await serve._deliverable_problems(
        agent, ["memo.md", "report.pdf", "good.txt", "missing.txt"])
    joined = " | ".join(problems)
    assert "placeholder" in joined and "memo.md" in joined, problems
    assert "parseable PDF" in joined, problems
    assert "missing.txt" in joined and "good.txt" not in joined, problems
    print("ok placeholder/parse gate:", problems)


async def test_retry_cap():
    reset("fail500")
    old_waits = serve.RETRY_WAITS
    serve.RETRY_WAITS = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    try:
        s = FakeSession(LONG_TASK, 21600)
        agent = serve.Agent(s)  # default PLE_MAX_RETRIES_PER_CALL=4
        assert agent.max_retries_per_call == 4
        agent.messages = [{"role": "user", "content": "hi"}]
        try:
            await agent.complete()
            raise AssertionError("500s should exhaust retries")
        except Exception:
            pass
    finally:
        serve.RETRY_WAITS = old_waits
    # 1 initial attempt + exactly 4 retries, not the old 10
    assert STATE["counts"]["fail500"] == 5, STATE["counts"]
    print("ok retry cap: 5 attempts (1+4)")


async def main():
    await test_fix_flow()
    await test_pass_stops()
    await test_empty_worker_sent_back()
    await test_missing_zip_created_by_harness()
    await test_deliverable_path_parsing()
    await test_smoke_single_phase()
    await test_read_only_gating()
    await test_token_cap_kill_switch_mock_run()
    await test_phase_share_and_pre_post_cap()
    await test_placeholder_and_parse_gate()
    await test_retry_cap()
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
