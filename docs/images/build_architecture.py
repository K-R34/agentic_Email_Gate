"""Render docs/images/architecture.png. Run: python docs/images/build_architecture.py"""
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).with_name("architecture.png")

COLORS = {
    "actor": ("#ECEFF1", "#455A64"),
    "compute": ("#FFF3E0", "#E65100"),
    "storage": ("#E8F5E9", "#2E7D32"),
    "messaging": ("#FCE4EC", "#AD1457"),
    "ai": ("#E3F2FD", "#1565C0"),
    "control": ("#F3E5F5", "#6A1B9A"),
    "human": ("#FFFDE7", "#F9A825"),
}
LINE = "#37474F"

fig, ax = plt.subplots(figsize=(19, 12.4))
ax.set_xlim(-1, 193)
ax.set_ylim(-12, 114)
ax.axis("off")


def zone(x0, y0, x1, y1, title, edge, pos="tl"):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.5",
                                fc="white", ec=edge, lw=1.6, ls=(0, (6, 4)), zorder=0))
    kw: dict[str, Any] = dict(fontsize=10, fontweight="bold", color=edge, zorder=1, linespacing=1.2)
    if pos == "tl":
        ax.text(x0 + 1.5, y1 - 1.3, title, va="top", **kw)
    elif pos == "tr":
        ax.text(x1 - 1.5, y1 - 1.3, title, va="top", ha="right", **kw)
    else:
        ax.text(x0 + 1.5, y0 + 1.0, title, va="bottom", **kw)


def box(cx, cy, w, h, title, sub, kind):
    fc, ec = COLORS[kind]
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=fc, ec=ec, lw=1.8, zorder=3))
    ax.text(cx, cy + h * 0.17, title, ha="center", va="center", fontsize=9.5, fontweight="bold",
            color="#1B2733", zorder=4)
    ax.text(cx, cy - h * 0.21, sub, ha="center", va="center", fontsize=8, color="#455A64", zorder=4,
            linespacing=1.25)


def arrow(points, label=None, lx: float = 0, ly: float = 0, dotted=False, both=False, bold=False, rot=0):
    style: dict[str, Any] = dict(color=LINE, lw=2.6 if bold else 1.5, ls=(0, (3, 3)) if dotted else "-", zorder=2)
    xs, ys = zip(*points)
    ax.plot(xs, ys, solid_capstyle="butt", **style)
    head = dict(arrowstyle="-|>", color=LINE, lw=0, mutation_scale=15 if bold else 12, zorder=5)
    ax.annotate("", xy=points[-1], xytext=points[-2], arrowprops=head)
    if both:
        ax.annotate("", xy=points[0], xytext=points[1], arrowprops=head)
    if label:
        ax.text(lx, ly, label, fontsize=8, color="#1B2733", ha="center", va="center", rotation=rot, zorder=6,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.95))


# Zones
zone(26, 87, 134, 107, "1. Ingest and queue  (AWS managed)", "#78909C")
zone(4, 58, 158, 79, "2. email_action_agent worker  (ECS Fargate, private subnets, two or more AZs)", "#E65100", "tr")
zone(21, 29.5, 158, 51, "3. Services called by the worker", "#1565C0", "bl")
zone(162, 29.5, 188, 79, "4. Reply and\nexceptions", "#F9A825")
zone(8, 1, 100, 18, "5. Audit and telemetry", "#2E7D32", "tr")
ax.text(188, 110, "Solid arrows: main request path.   Dashed arrows: exceptions, approval, audit and clarification.",
        ha="right", va="center", fontsize=8.5, color="#455A64", style="italic")

# Nodes
box(14, 97, 16, 11, "Sender", "authorized\nenterprise user", "actor")
box(42, 97, 22, 11, "Amazon SES", "inbound mail,\nraw copy in S3", "messaging")
box(80, 97, 28, 11, "SNS + Lambda ingest", "verdicts, filter, thread ID", "compute")
box(118, 97, 28, 11, "SQS FIFO queue", "one group per thread,\ndead-letter queue", "messaging")

box(26, 66, 34, 12, "Parse and de-duplicate", "newest message only,\nquoted text untrusted", "compute")
box(74, 66, 30, 12, "Agent loop and policy", "bounded steps, case and\npercentage grounded in email", "compute")
box(126, 66, 44, 12, "Agent gateway", "sender allowlist, approval threshold,\ncall budget, kill switch, dry run", "compute")

box(38, 40, 28, 12, "DynamoDB", "thread ledger,\nde-duplication", "storage")
box(74, 40, 28, 12, "Amazon Bedrock", "function calling + Guardrails\n(replaces the mock LLM)", "ai")
box(118, 40, 24, 12, "Step Functions", "approval above threshold,\nnamed approver (SSO)", "control")
box(146, 40, 20, 12, "Enterprise API", "change_case_fees", "control")

box(175, 66, 22, 12, "Operations review", "dead-letter queue, alarm,\nunknown outcomes", "human")
box(175, 40, 22, 12, "Amazon SES", "threaded reply", "messaging")

box(24, 8, 26, 11, "S3 audit archive", "Object Lock", "storage")
box(64, 8, 32, 11, "CloudWatch + X-Ray", "run trace, metrics, alarms", "storage")

# Controls bar
fc, ec = COLORS["control"]
ax.add_patch(FancyBboxPatch((4, -10), 184, 6.5, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=1.6))
ax.text(96, -6.75, "Cross-cutting controls:  KMS  |  Secrets Manager  |  IAM task roles  |  VPC endpoints and egress "
        "allowlist  |  AppConfig: allowed senders, approval threshold, kill switch", ha="center", va="center",
        fontsize=9, fontweight="bold", color="#1B2733")

# Request path
arrow([(22, 97), (31, 97)], bold=True)
arrow([(53, 97), (66, 97)], bold=True)
arrow([(94, 97), (104, 97)], bold=True)
arrow([(118, 91.5), (118, 84), (26, 84), (26, 72)], "thread order", 72, 84, bold=True)
arrow([(43, 66), (59, 66)], "message + thread", 51, 69, bold=True)
arrow([(89, 66), (104, 66)], "validated calls", 96.5, 69, bold=True)
arrow([(38, 60), (38, 46)], "ledger", 38, 53, both=True)
arrow([(74, 60), (74, 46)], "history in, proposed calls out", 74, 53, both=True)
arrow([(118, 60), (118, 46)], "over threshold", 118, 53, dotted=True)
arrow([(146, 60), (146, 46)], "execute", 146, 53, bold=True)
arrow([(156, 40), (164, 40)], bold=True)
arrow([(175, 34), (175, 25), (2, 25), (2, 97), (6, 97)], "threaded reply from confirmed results", 90, 25, bold=True)

# Exceptions, clarification and audit
arrow([(148, 66), (164, 66)], dotted=True)
arrow([(74, 72), (74, 81), (191, 81), (191, 40), (186, 40)], "ambiguous or rejected: ask the sender", 130, 81,
      dotted=True)
arrow([(14, 60), (14, 13.5)], "audit record, trace", 14, 36, dotted=True, rot=90)
arrow([(37, 8), (48, 8)], dotted=True)

fig.savefig(str(OUT), dpi=170, bbox_inches="tight", facecolor="white")
print(OUT)
