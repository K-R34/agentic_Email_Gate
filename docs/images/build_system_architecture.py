"""Render docs/images/system-architecture.png (the code as built). Run: python docs/images/build_system_architecture.py"""
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).with_name("system-architecture.png")

COLORS = {
    "actor": ("#ECEFF1", "#455A64"),
    "app": ("#FFF3E0", "#E65100"),
    "domain": ("#F3E5F5", "#6A1B9A"),
    "infra": ("#E3F2FD", "#1565C0"),
    "data": ("#E8F5E9", "#2E7D32"),
    "server": ("#FCE4EC", "#AD1457"),
}
LINE = "#37474F"

fig, ax = plt.subplots(figsize=(22, 12.8))
ax.set_xlim(-8, 214)
ax.set_ylim(-1, 122)
ax.axis("off")


def zone(x0, y0, x1, y1, title, edge, pos="tl", fc="white", fs=10, lw=1.6):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.5",
                                fc=fc, ec=edge, lw=lw, ls=(0, (6, 4)), zorder=0))
    kw: dict[str, Any] = dict(fontsize=fs, fontweight="bold", color=edge, zorder=1)
    if pos == "tl":
        ax.text(x0 + 1.5, y1 - 1.0, title, va="top", **kw)
    elif pos == "bl":
        ax.text(x0 + 1.5, y0 + 0.8, title, va="bottom", **kw)
    else:
        ax.text(x1 - 1.5, y1 - 1.0, title, va="top", ha="right", **kw)


def box(cx, cy, w, h, title, sub, kind):
    fc, ec = COLORS[kind]
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                fc=fc, ec=ec, lw=1.6, zorder=3))
    ax.text(cx, cy + h * 0.2, title, ha="center", va="center", fontsize=9, fontweight="bold",
            color="#1B2733", zorder=4)
    ax.text(cx, cy - h * 0.17, sub, ha="center", va="center", fontsize=7.6, color="#37474F", zorder=4,
            linespacing=1.25)


def arrow(points, label=None, lx: float = 0, ly: float = 0, dotted=False, both=False, bold=False, rot=0):
    style: dict[str, Any] = dict(color=LINE, lw=2.4 if bold else 1.4, ls=(0, (3, 3)) if dotted else "-", zorder=2)
    xs, ys = zip(*points)
    ax.plot(xs, ys, solid_capstyle="butt", **style)
    head = dict(arrowstyle="-|>", color=LINE, lw=0, mutation_scale=14 if bold else 11, zorder=5)
    ax.annotate("", xy=points[-1], xytext=points[-2], arrowprops=head)
    if both:
        ax.annotate("", xy=points[0], xytext=points[1], arrowprops=head)
    if label:
        ax.text(lx, ly, label, fontsize=7.6, color="#1B2733", ha="center", va="center", rotation=rot, zorder=6,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.95))


ax.text(-6, 120, "email_action_agent: system architecture as built (files, classes, processes, data, calls)",
        fontsize=13, fontweight="bold", color="#1B2733", va="center")

# Zones
zone(1, 25, 141, 100, "Process 1: python -m email_action_agent  (src/email_action_agent)", "#455A64", "bl")
zone(3, 78, 139, 97.5, "application/", "#E65100", "bl", fc="#FFFAF3", fs=9, lw=1.0)
zone(3, 50, 139, 70, "domain/  (pure rules, no I/O)", "#6A1B9A", "bl", fc="#FBF6FC", fs=9, lw=1.0)
zone(3, 28, 139, 48.5, "infrastructure/", "#1565C0", "bl", fc="#F5FAFE", fs=9, lw=1.0)
zone(148, 25, 212, 100, "Process 2: mock server  (Flask, 127.0.0.1:5000)", "#AD1457", "bl")
zone(1, 1, 141, 20, "Local files and data", "#2E7D32", "tl")

# Top row
box(13, 111, 22, 9, "emails/*.txt", "RFC-822 fixtures\n(1.txt, 2.txt, 3.txt)", "actor")
box(50, 111, 36, 9, "cli.py   main()", "argparse flags; builds client, gateway,\nstate store, trace and the agent", "actor")
box(95, 111, 30, 9, "stdout (JSON)", "status, reply, tool_results,\napproval_keys, run_id", "actor")

# Steps
ax.add_patch(FancyBboxPatch((118, 102), 94, 18, boxstyle="round,pad=0,rounding_size=1.2", fc="#FAFAFA",
                            ec="#90A4AE", lw=1.2, zorder=1))
ax.text(120, 118.5, "Runtime flow for each email (in conversation order)", fontsize=8.8, fontweight="bold",
        color="#1B2733", va="top")
ax.text(120, 115.4,
        "1  parse_email: newest message is the prompt; quoted text becomes untrusted history\n"
        "2  extract_requests: case + percentage the email actually states\n"
        "3  MockApiClient POST /chat (history + prompt)  ->  proposed function_calls\n"
        "4  validate_function_calls (grounded in the email), then ToolGateway.authorize\n"
        "5  ToolExecutor POST /function/change_case_fees  ->  fees; results POST /chat -> final reply\n"
        "6  reply + tool_results printed as JSON; ledger (SQLite) and trace (JSONL) written",
        fontsize=7.8, color="#37474F", va="top", linespacing=1.45)

# Application layer
box(25, 88, 40, 11, "agent.py   EmailActionAgent", "bounded ReAct loop (--max-steps)\nhistory, ledger, de-duplication", "app")
box(74, 88, 44, 11, "gateway.py   ToolGateway", "GatewayPolicy: sender allowlist, call budget,\napproval threshold, kill switch, dry run", "app")
box(118, 88, 36, 11, "responses.py", "compose_action_reply and\ncompose_independent_replies", "app")

# Ports strip
ax.add_patch(FancyBboxPatch((6, 72.5), 130, 4, boxstyle="round,pad=0,rounding_size=0.8", fc="#FFF8E1",
                            ec="#F9A825", lw=1.4, zorder=3))
ax.text(71, 74.5, "application/ports.py  Protocols (the seams):  LlmClient  |  ToolGatewayPort  |  MemoryStore  |  "
        "TraceSink  |  Notifier (not wired: replies are returned, not emailed)",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color="#5D4037", zorder=4)

# Domain layer
box(22, 60.5, 34, 11, "domain/models.py", "ParsedEmail, ConversationTurn,\nFunctionCall, ToolResult,\nChatReply, ProcessOutcome", "domain")
box(60, 60.5, 34, 11, "domain/policy.py", "extract_requests (regex)\nvalidate_function_calls:\nrejects ungrounded calls", "domain")
box(98, 60.5, 34, 11, "domain/tools.py", "ToolRegistry, ToolSpec,\nCHANGE_CASE_FEES: schema,\nbounds, mutating, risk", "domain")
box(128, 60.5, 18, 11, "errors.py", "AgentError,\nPolicyError, ApiError,\nTransportError", "domain")

# Infrastructure layer
box(15, 38, 22, 11, "email_parser.py", "parse_email, infer_role;\nquoted text = untrusted", "infra")
box(39, 38, 22, 11, "state_store.py", "StateStore\nSQLite ledger", "infra")
box(63, 38, 22, 11, "trace.py", "TraceRecorder\nJSON-lines + metrics", "infra")
box(89, 38, 24, 11, "executor.py", "ToolExecutor\nruns approved calls", "infra")
box(122, 38, 32, 11, "mock_client.py   MockApiClient", "UrllibJsonTransport; retries, timeouts,\nHTTP/JSON error mapping", "infra")

# Files zone
box(39, 9, 30, 10, "--state-file  (SQLite)", "table state: processed_ids,\nconfirmed_actions, active_discounts", "data")
box(70, 9, 28, 10, "--trace-file  (JSONL)", "events + metrics summary,\nno email text", "data")
box(102, 9, 26, 10, "--kill-switch-file", "ToolGateway refuses actions\nwhile the file exists", "data")

# Mock server
box(180, 91, 56, 9, "run_mock_server.py", "--port, --seed (repeatable failures); adds GET /agent-state", "server")
box(164, 66, 28, 14, "server.py  MockLLMServer", "scripted 'LLM': exact-phrase\nmatch -> function_calls;\n10% fail, 10% bad reversal", "server")
box(198, 66, 26, 14, "CASES_DB (in memory)", "123 Project Important\n  fees 100,000\n456 Project Boring  10,000", "server")
box(180, 38, 58, 13, "server.py   Flask app", "POST /chat\nPOST /function/change_case_fees  (10% 504 timeout)\nGET /agent-state  (added by run_mock_server.py)", "server")

# Local files legend
ax.text(148, 18, "Solid arrow = call or data flow     Dashed arrow = reads/writes a file, or 'uses'\n"
        "Colours: orange application, purple domain, blue infrastructure,\ngreen local data, pink mock server",
        fontsize=8, color="#455A64", va="top", linespacing=1.4)

# Arrows: entry
arrow([(24, 111), (32, 111)], "--email", 28, 113.8, bold=True)
arrow([(68, 111), (80, 111)], "print", 74, 113.8, bold=True)
arrow([(40, 106.5), (40, 103), (30, 103), (30, 93.5)], "process_file(path)", 35, 104.2, bold=True)
arrow([(5, 106.5), (5, 103), (-3, 103), (-3, 38), (4, 38)], "reads fixture file", -3, 70, dotted=True, rot=90)

# Application internals
arrow([(45, 88), (52, 88)], bold=True)
arrow([(15, 93.5), (15, 95.5), (118, 95.5), (118, 93.5)], "reply from confirmed results", 66, 95.5, bold=True)
arrow([(30, 82.5), (30, 69), (55, 69), (55, 66)], "extract / validate", 43, 69, dotted=True)
arrow([(90, 82.5), (90, 66)], "tool specs", 90, 69, dotted=True)

# Application to infrastructure
arrow([(41, 82.5), (41, 46.5), (122, 46.5)], dotted=False)
for x in (15, 39, 63, 122):
    arrow([(x, 46.5), (x, 43.5)])
ax.text(52, 46.5, "via ports: parse_email, MemoryStore, TraceSink, LlmClient", fontsize=7.6, ha="center", va="center",
        color="#1B2733", zorder=6, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.95))
arrow([(79, 82.5), (79, 43.5)], "execute(call)", 79, 52, bold=True)
arrow([(101, 38), (106, 38)], bold=True)

# To the mock server
arrow([(138, 38), (151, 38)], both=True, bold=True)
ax.text(144.5, 31.5, "HTTP\nJSON", fontsize=8, fontweight="bold", color="#AD1457", ha="center", va="center", zorder=6,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
arrow([(180, 86.5), (180, 44.5)], "imports app", 180, 80, dotted=True)
arrow([(164, 44.5), (164, 59)], "/chat", 164, 51, bold=True)
arrow([(198, 44.5), (198, 59)], "fees read / write", 198, 51, bold=True)

# To local files
arrow([(39, 32.5), (39, 14)], "read / write", 39, 22, dotted=True, both=True)
arrow([(63, 32.5), (63, 14)], "append events", 63, 22, dotted=True)

fig.savefig(str(OUT), dpi=150, bbox_inches="tight", facecolor="white")
print(OUT)
