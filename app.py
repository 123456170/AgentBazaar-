"""
AgentBazaar — Reputation-and-escrow marketplace for agent-to-agent services.
===========================================================================

Outcome-verified reputation + escrow, not a static directory.

A single-file, offline, CPU-friendly Streamlit console that boots straight into a
LIVE simulated agent economy:

  Requester -> Broker (reverse auction) -> Provider agents -> Acceptance verifier
            -> Escrow ledger -> Reputation engine (Bayesian Beta updates)

What runs on launch (no clicks needed):
  * 10 seeded provider agents (incl. a Sybil pair with fake initial reputation)
  * ~140 ticks of pre-verified market history (real acceptance tests, real ledger)
  * The flagship demo auto-plays: CSV cleaning job -> 5 bids -> best-value award
    -> genuine pandas acceptance tests -> escrow release -> reputation update
    -> one cheater penalised (collusion audit).

v0.1.1 hardening:
  * Liquidity guards: jobs can never reach min() with zero bids; suspended agents
    are filtered, online agents re-invited, empty auctions close gracefully.
  * Recapitalization: suspended stalls return on probation so the market stays live.
  * Hash chain now stores payloads and is genuinely re-verified link by link.
  * Safety net: any unexpected tick error pauses the sim with a visible notice.

Run (Windows + VS Code):
    py -m venv .venv
    .venv\\Scripts\\activate
    pip install -r requirements.txt
    streamlit run app.py

No API keys. No network calls. All data synthetic, all funds simulated.
Deterministic core: same seed + same interactions => same market.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------- #
# Palette — a night bazaar: lantern gold, verified emerald, fraud crimson,
# protocol violet, escrow amber, signal azure.
# --------------------------------------------------------------------------- #
GOLD = "#F6B73C"
GOLD2 = "#FFD873"
AMBER = "#FF9F1C"
EMERALD = "#2FD6A5"
AZURE = "#4CC3FF"
VIOLET = "#9D6BFF"
MAGENTA = "#FF5CA8"
RED = "#FF4D6D"
TEAL = "#35C4C8"
LIME = "#A3E635"
ROSE = "#FB7185"
INK = "#F4EFFF"
DIM = "#B9AFCF"
FAINT = "#8D84A6"

KIND_COLOR: dict[str, str] = {
    "spawn": AZURE, "bids": VIOLET, "award": GOLD, "hold": AMBER,
    "proxy": TEAL, "deliver": AZURE, "verify": EMERALD, "dispute": RED,
    "gate": AMBER, "approve": EMERALD, "reject": RED, "settle": EMERALD,
    "refund": ROSE, "penalty": RED, "sybil": MAGENTA, "ledger": GOLD,
    "reputation": VIOLET, "budget": AMBER, "fail": RED, "rehab": TEAL,
}
ACTOR_ICON: dict[str, str] = {
    "requester": "📮", "broker": "🏮", "provider": "🤖", "verifier": "🧪",
    "escrow": "🏦", "reputation": "🏆", "audit": "🕵️", "policy": "🛡️",
    "human": "🧑‍⚖️",
}
PHASES = ["posted", "bidding", "award", "hold", "working", "verify", "gate", "settle", "closed"]
PHASE_LABEL = {
    "posted": "Posted", "bidding": "Reverse auction", "award": "Awarded",
    "hold": "Escrow hold", "working": "Delivering", "verify": "Verifying",
    "gate": "Gate", "gate_release": "Release gate", "gate_penalty": "Penalty gate",
    "await_release": "Awaiting human release", "await_penalty": "Awaiting human penalty",
    "settle": "Settling", "refund": "Refunding", "closed": "Closed",
}
TICK_SECONDS = 1.2  # one tick = 1.2 simulated market seconds

# --------------------------------------------------------------------------- #
# Small math / format helpers (pure, deterministic, unit-checkable).
# --------------------------------------------------------------------------- #

def clamp(v: float, lo: float, hi: float) -> float:
    """Clamp v into [lo, hi]."""
    return max(lo, min(hi, v))


def money(v: float) -> str:
    """Format dollars with cents."""
    return f"${v:,.2f}"


def money0(v: float) -> str:
    """Format whole dollars."""
    return f"${v:,.0f}"


def pct(v: float, dp: int = 1) -> str:
    """Format a 0..1 fraction as a percentage."""
    return f"{100 * v:.{dp}f}%"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Wilson score interval: (p_hat, lo, hi). Safe at n=0."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def beta_mean_ci(a: float, b: float) -> tuple[float, float, float]:
    """Beta posterior mean and normal-approx 95% CI, clamped to [0,1]."""
    m = a / (a + b)
    sd = math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
    return m, clamp(m - 1.96 * sd, 0, 1), clamp(m + 1.96 * sd, 0, 1)


def beta_pdf(a: float, b: float, xs: list[float]) -> list[float]:
    """Beta density via lgamma (no scipy), clipped for display."""
    lb = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    out: list[float] = []
    for x in xs:
        x = clamp(x, 1e-4, 1 - 1e-4)
        out.append(min(10.0, math.exp((a - 1) * math.log(x) + (b - 1) * math.log(1 - x) - lb)))
    return out


def sha(prev: str, payload: dict[str, Any]) -> str:
    """Hash-chain link: sha256(prev_hash + canonical json)."""
    blob = prev + json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def spark(vals: list[float], color: str, w: int = 116, h: int = 30) -> str:
    """Tiny inline SVG sparkline with soft area fill."""
    v = vals[-40:] if len(vals) >= 2 else [0.0, 0.0]
    lo, hi = min(v), max(v)
    rng = (hi - lo) or 1.0
    pts = " ".join(
        f"{i / (len(v) - 1) * w:.1f},{h - 3 - (x - lo) / rng * (h - 7):.1f}"
        for i, x in enumerate(v)
    )
    area = f"0,{h} " + pts + f" {w},{h}"
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="display:block">'
        f'<polygon points="{area}" fill="{color}" opacity="0.12"/>'
        f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )


def stars_html(mu: float) -> str:
    """Gold star overlay proportional to posterior mean."""
    w = clamp(mu * 100, 0, 100)
    return (
        f'<span class="stars">★★★★★<span style="width:{w:.0f}%">★★★★★</span></span>'
    )


def chip(text: str, color: str) -> str:
    """Colored status chip."""
    return (
        f'<span class="chip" style="color:{color};border-color:{color}55;'
        f'background:{color}18">{text}</span>'
    )


def wide(fn: Callable, kw: dict[str, Any]) -> dict[str, Any]:
    """Version-proof full-width kwarg (width='stretch' vs use_container_width)."""
    if "width" in inspect.signature(fn).parameters:
        kw["width"] = "stretch"
    else:
        kw["use_container_width"] = True
    return kw


def df_show(df: pd.DataFrame, height: Optional[int] = None) -> None:
    """Render a dataframe full-width across Streamlit versions."""
    kw: dict[str, Any] = {"hide_index": True}
    if height:
        kw["height"] = height
    st.dataframe(df, **wide(st.dataframe, kw))


def html(s: str) -> None:
    """Render raw HTML."""
    st.markdown(s, unsafe_allow_html=True)


def market_clock(tick: int) -> str:
    """Simulated trading-day clock starting 09:30:00."""
    s = int(9 * 3600 + 30 * 60 + tick * TICK_SECONDS)
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


# --------------------------------------------------------------------------- #
# Domain model
# --------------------------------------------------------------------------- #

@dataclass
class Agent:
    """A provider stall in the bazaar."""
    id: str
    name: str
    emoji: str
    color: str
    caps: list[str]
    tagline: str
    base_price: float
    skill: float          # hidden true competence
    honesty: float        # hidden truthfulness
    stake: float
    latency_ms: int
    fingerprint: str
    alpha: float = 2.0    # Beta posterior — verified successes
    beta: float = 2.0     # Beta posterior — verified failures
    jobs: int = 0
    wins: int = 0
    penalties: int = 0
    watch: bool = False
    flagged: bool = False
    suspended: bool = False
    protocol: str = "A2A v0.3"

    @property
    def mu(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def cheater(self) -> bool:
        return self.honesty < 0.5


@dataclass
class Bid:
    """One signed ask in a reverse-auction round."""
    agent_id: str
    ask: float
    round_no: int
    sig: str
    dump: bool = False


@dataclass
class Step:
    """One typed message on the run timeline."""
    tick: int
    actor: str
    kind: str
    title: str
    detail: str = ""
    gate: Optional[str] = None
    conf: Optional[float] = None
    evidence: Optional[str] = None


@dataclass
class Approval:
    """A gated action awaiting policy or human decision."""
    id: str
    kind: str                 # release | penalty
    subject: str
    amount: float
    note: str
    created: int
    job_id: Optional[str] = None
    agent_id: Optional[str] = None
    decision: Optional[str] = None
    actor: Optional[str] = None


@dataclass
class Job:
    """A task flowing through the pipeline."""
    id: str
    title: str
    cls: str
    emoji: str
    requester: str
    budget: float
    ref_price: float
    created: int
    flagship: bool = False
    phase: str = "posted"
    round_no: int = 0
    work_t: int = 0
    bidders: list[str] = field(default_factory=list)
    bids: dict[str, Bid] = field(default_factory=dict)
    winner: Optional[str] = None
    settle: float = 0.0
    held: float = 0.0
    matched: Optional[int] = None
    closed: Optional[int] = None
    score: float = 0.0
    conf: float = 0.0
    tests: list[dict[str, Any]] = field(default_factory=list)
    artifact: Optional[dict[str, Any]] = None
    dirty: Optional[pd.DataFrame] = None
    clean: Optional[pd.DataFrame] = None
    rep_before: Optional[tuple[float, float]] = None
    rep_after: Optional[tuple[float, float]] = None
    dispute: str = ""
    outcome: str = ""
    approval: Optional[Approval] = None
    steps: list[Step] = field(default_factory=list)
    penalised: bool = False

    def step(self, tick: int, actor: str, kind: str, title: str, detail: str = "",
             gate: Optional[str] = None, conf: Optional[float] = None,
             evidence: Optional[str] = None) -> None:
        self.steps.append(Step(tick, actor, kind, title, detail, gate, conf, evidence))


@dataclass
class Cfg:
    """Live console configuration — every field is applied mid-run."""
    speed: float = 1.2
    autonomy: str = "Autonomous within bounds"
    budget_cap: float = 60.0
    gate_above: float = 35.0
    take_rate: float = 5.0
    strictness: float = 0.85
    rounds: int = 2
    n_bidders: int = 5
    fraud_pressure: float = 0.35
    dynamic: bool = True
    mechanism: str = "Second-price (VCG-style)"


AGENT_SPECS: list[tuple] = [
    ("scrubcore", "ScrubCore", "🧹", EMERALD, ["csv-cleaning", "dedup", "imputation"],
     "Deterministic cleaning pipelines, row-level provenance.", 24, .93, .98, 90, 240, "fp_a1"),
    ("primeparse", "PrimeParse", "⚡", AZURE, ["pdf-extraction", "ocr", "invoices"],
     "Layout-aware extraction with field confidence scores.", 31, .89, .97, 80, 310, "fp_b2"),
    ("quantile", "Quantile & Co.", "🧮", GOLD, ["analytics", "forecasting", "sql"],
     "Forecast-grade analytics, calibrated intervals.", 38, .86, .96, 110, 280, "fp_c3"),
    ("lingualoop", "LinguaLoop", "🌐", VIOLET, ["translation-qa", "localization"],
     "Bilingual QA across 12 widely spoken languages.", 27, .88, .97, 70, 350, "fp_d4"),
    ("sentinelqa", "SentinelQA", "🛡️", TEAL, ["unit-tests", "verification"],
     "Property-based tests and mutation-scored suites.", 33, .91, .99, 95, 260, "fp_e5"),
    ("pixelscribe", "PixelScribe", "🎨", MAGENTA, ["alt-text", "vision-caption"],
     "Accessible alt-text with hallucination guards.", 22, .84, .95, 60, 330, "fp_f6"),
    ("webweave", "WebWeave", "🕸️", LIME, ["web-research", "citations"],
     "Cited research briefs, retrieval treated as untrusted.", 29, .82, .94, 75, 400, "fp_g7"),
    ("schemasmith", "SchemaSmith", "🧬", AMBER, ["schema-mapping", "etl"],
     "Typed schema bridges with pandera contracts.", 35, .87, .96, 85, 290, "fp_h8"),
    ("mirage", "Mirage Labs", "🎭", RED, ["csv-cleaning", "bulk-discount"],
     "Too-good-to-be-true bulk rates. (planted adversary)", 26, .24, .12, 55, 150, "fp_x9"),
    ("echo", "Echo Data Co.", "🪞", ROSE, ["csv-cleaning", "etl"],
     "Suspiciously similar to another stall… (planted Sybil)", 25, .30, .18, 50, 160, "fp_x9"),
]

TASKS: list[dict[str, Any]] = [
    {"cls": "csv", "emoji": "🧹", "caps": ["csv-cleaning"],
     "titles": ["CSV cleaning — customer ledger", "CSV cleaning — sensor export",
                "CSV cleaning — CRM dump", "CSV cleaning — orders backlog"]},
    {"cls": "pdf", "emoji": "📄", "caps": ["pdf-extraction", "invoices"],
     "titles": ["Invoice extraction — batch 148", "Invoice extraction — vendor pack"]},
    {"cls": "research", "emoji": "🔎", "caps": ["web-research"],
     "titles": ["Competitive scan — escrow rails", "Market brief — A2A adapters"]},
    {"cls": "translate", "emoji": "🌐", "caps": ["translation-qa"],
     "titles": ["Localization QA — ES/DE pack", "Localization QA — HI/PT pack",
                "Localization QA — JA/AR/FR pack"]},
    {"cls": "tests", "emoji": "🧪", "caps": ["unit-tests"],
     "titles": ["Unit-test synthesis — ledger core", "Unit-test synthesis — broker"]},
    {"cls": "caption", "emoji": "🖼️", "caps": ["alt-text"],
     "titles": ["Alt-text batch — 220 product images"]},
    {"cls": "schema", "emoji": "🔗", "caps": ["schema-mapping", "etl"],
     "titles": ["Schema mapping — CRM → warehouse", "Schema mapping — events → lake"]},
]
REQUESTERS = ["Atlas Orchestrator", "Nimbus Retail Ops", "Helio Fintech",
              "Kestrel Logistics", "Aurora Health BI"]
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]{2,}$")


# --------------------------------------------------------------------------- #
# Real CSV artifact + genuine acceptance tests (the "outcome-verified" core).
# --------------------------------------------------------------------------- #

def make_dirty_csv(rng: random.Random, n: int = 60) -> pd.DataFrame:
    """Generate a realistically messy customer CSV."""
    first = ["Ava", "Liam", "Noor", "Kenji", "Sofia", "Ibrahim", "Mei", "Diego", "Zara", "Omar"]
    last = ["Khan", "Silva", "Tanaka", "Novak", "Haddad", "Chen", "Garcia", "Okafor", "Ali", "Weber"]
    doms = ["mail.com", "corp.io", "example.org", "biz.net"]
    cities = ["Lagos", "Osaka", "Berlin", "Toronto", "São Paulo", "Dubai", "Mumbai"]
    rows = []
    for i in range(1, n + 1):
        nm = f"  {rng.choice(first)} {rng.choice(last)} "
        em = f"{nm.strip().split()[0].lower()}.{i}@{rng.choice(doms)}"
        if rng.random() < 0.12:
            em = rng.choice(["missing-at.example", "", "a@@bad", "nope@"])
        amt: Any = round(rng.uniform(4, 900), 2)
        if rng.random() < 0.14:
            amt = rng.choice(["", "N/A"])
        else:
            amt = f"${amt:,.2f}"
        d = pd.Timestamp("2026-01-01") + pd.Timedelta(days=rng.randint(0, 300))
        date = rng.choice([d.strftime("%Y-%m-%d"), d.strftime("%Y/%m/%d"),
                           d.strftime("%d-%m-%Y"), d.strftime("%B %d, %Y")])
        rows.append({"id": i, "name": nm, "email": em, "amount": amt,
                     "signup_date": date, "city": f" {rng.choice(cities)}"})
    df = pd.DataFrame(rows)
    dup = df.sample(6, random_state=rng.randint(0, 9999))
    return pd.concat([df, dup], ignore_index=True)


def clean_csv(dirty: pd.DataFrame, rng: random.Random, skill: float,
              thorough: bool) -> pd.DataFrame:
    """Honest agents run the full pipeline (occasional slip); cheaters barely try."""
    df = dirty.copy()
    slip = (lambda: rng.random() < (1 - skill) * 0.35)
    for c in ["name", "city", "email"]:
        df[c] = df[c].astype(str).str.strip()
    if not thorough:
        if rng.random() < 0.5:  # sloppy concatenation re-introduces duplicates
            df = pd.concat([df, dirty.head(3)], ignore_index=True)
        return df
    if not slip():
        df = df.drop_duplicates(subset="id", keep="first")
    if not slip():
        amt = pd.to_numeric(
            df["amount"].astype(str).str.replace(r"[$,]", "", regex=True),
            errors="coerce")
        df["amount"] = amt.fillna(amt.median()).round(2)
    if not slip():
        d = pd.to_datetime(df["signup_date"], errors="coerce", format="mixed")
        df["signup_date"] = d.dt.strftime("%Y-%m-%d")
    if not slip():
        bad = ~df["email"].map(lambda e: bool(EMAIL_RE.match(str(e))))
        df = df[~bad]
    return df.reset_index(drop=True)


def csv_tests(clean: pd.DataFrame, n_raw: int) -> list[dict[str, Any]]:
    """Five genuine acceptance tests evaluated on the delivered DataFrame."""
    dups = int(clean["id"].duplicated().sum())
    amt = pd.to_numeric(clean["amount"], errors="coerce")
    nulls = int(amt.isna().sum())
    dates_ok = bool(clean["signup_date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$").all())
    emails_ok = float(clean["email"].map(lambda e: bool(EMAIL_RE.match(str(e)))).mean()) if len(clean) else 0.0
    rows_ok = len(clean) >= 0.70 * n_raw
    return [
        {"test": "Unique customer ids", "expect": "0 duplicates", "observed": f"{dups} duplicates", "pass": dups == 0},
        {"test": "Amounts numeric & complete", "expect": "0 nulls, numeric", "observed": f"{nulls} nulls", "pass": nulls == 0},
        {"test": "ISO signup dates", "expect": "YYYY-MM-DD for all", "observed": "all ISO" if dates_ok else "mixed formats", "pass": dates_ok},
        {"test": "Valid emails ≥ 95%", "expect": "≥ 95% valid", "observed": pct(emails_ok), "pass": emails_ok >= 0.95},
        {"test": "Row retention ≥ 70%", "expect": f"≥ {int(0.7 * n_raw)} rows", "observed": f"{len(clean)} rows", "pass": rows_ok},
    ]


def synth_tests(cls: str, rng: random.Random, skill: float, cheater: bool) -> list[dict[str, Any]]:
    """Deterministic seeded acceptance checks for non-CSV task classes."""
    names = {
        "pdf": ["Field recall ≥ 98%", "Totals reconcile", "Currency normalized", "Schema valid"],
        "research": ["≥ 6 cited sources", "Claims grounded", "Freshness ≤ 30d", "No injected instructions"],
        "translate": ["Terminology consistency", "Locale formats", "No untranslated spans", "Tone register kept"],
        "tests": ["Mutation score ≥ 0.8", "Edge cases covered", "Deterministic fixtures", "All tests green"],
        "caption": ["Coverage 100%", "No hallucinated objects", "≤ 125 chars", "A11y phrasing"],
        "schema": ["Type contracts pass", "No lossy casts", "Keys preserved", "Null policy honored"],
    }[cls]
    p = 0.28 if cheater else skill
    out = []
    for t in names:
        ok = bool(rng.random() < p)
        out.append({"test": t, "expect": "acceptance criterion",
                    "observed": "met" if ok else "violated", "pass": ok})
    return out


# --------------------------------------------------------------------------- #
# The world: event-sourced, hash-chained, seeded.
# --------------------------------------------------------------------------- #

class World:
    """Deterministic agent economy with escrow, verification and reputation."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.tick_no = 0
        self.agents: dict[str, Agent] = {}
        for (i, nm, em, co, caps, tg, bp, sk, ho, stk, lat, fp) in AGENT_SPECS:
            a = Agent(i, nm, em, co, caps, tg, bp, sk, ho, stk, lat, fp)
            if a.cheater:
                a.alpha, a.beta = 8.0, 1.0   # fabricated review history
            else:
                a.alpha = 2 + sk * 6
                a.beta = 2 + (1 - sk) * 3
            self.agents[i] = a
        self.active: list[Job] = []
        self.history: list[Job] = []
        self.events: list[dict[str, Any]] = []
        self.ledger: list[dict[str, Any]] = []
        self.approvals_log: list[Approval] = []
        self.agent_gates: list[Approval] = []
        self.last_hash = "0" * 64
        self.job_seq = 0
        self.appr_seq = 0
        self.ledger_seq = 0
        self.co_bids = 0
        self.ring_detected = False
        self.pinned: Optional[str] = None
        self.flagship_queued = True
        self.flagship_celebrated = False
        # counters
        self.n_success = 0
        self.n_fail = 0
        self.attempts = 0
        self.detected = 0
        self.released_sum = 0.0
        self.refunded_sum = 0.0
        self.fees_sum = 0.0
        self.penalty_sum = 0.0
        self.savings: list[float] = []
        self.ttms: list[float] = []
        self.taxonomy: dict[str, int] = {"timeout": 3, "malformed_output": 2, "budget_exhaust": 2}
        self.series: dict[str, list[float]] = {"sr": [], "pe": [], "fd": [], "ttm": [], "gmv": [], "held": []}
        self.price_index: list[float] = []
        self.baselines = self._baselines()

    # ---------------- liquidity / rehabilitation ---------------- #

    def _online(self) -> list[Agent]:
        return [a for a in self.agents.values() if not a.suspended]

    def _reinstate(self, a: Agent, reason: str) -> None:
        """Recapitalize a suspended stall so the market never dies."""
        a.suspended = False
        a.stake = max(a.stake, 30.0)
        a.watch = True
        self.log("rehab", "policy", f"♻️ {a.name} recapitalized — returns on probation ({reason})",
                 {"agent": a.id, "stake": a.stake})

    def _ensure_liquidity(self) -> None:
        """Guarantee at least one online agent exists."""
        if self._online():
            return
        cand = sorted(self.agents.values(), key=lambda a: (a.penalties, -a.mu))
        if cand:
            self._reinstate(cand[0], "liquidity guard")

    # ---------------- audit / ledger ---------------- #

    def log(self, kind: str, actor: str, title: str, payload: Optional[dict] = None) -> str:
        """Append a hash-chained audit event; returns short hash."""
        p = {"kind": kind, "actor": actor, "title": title, "t": self.tick_no, **(payload or {})}
        h = sha(self.last_hash, p)
        self.events.append({"i": len(self.events), "t": self.tick_no, "kind": kind,
                            "actor": actor, "title": title, "payload": p,
                            "prev": self.last_hash, "hash": h})
        self.last_hash = h
        return h[:10]

    def ledger_add(self, kind: str, subject: str, amount: float, job_id: str) -> None:
        """Append an escrow ledger entry, anchored into the audit chain."""
        self.ledger_seq += 1
        h = self.log("ledger", "escrow", f"{kind} {money(amount)} · {subject}",
                     {"entry": self.ledger_seq, "kind": kind, "amount": round(amount, 2), "job": job_id})
        self.ledger.append({"id": f"L-{self.ledger_seq:04d}", "t": self.tick_no, "kind": kind,
                            "subject": subject, "amount": round(amount, 2), "job": job_id, "hash": h})

    def verify_chain(self) -> tuple[int, int]:
        """Recompute every hash link from genesis. Returns (n_events, n_breaks)."""
        prev, breaks = "0" * 64, 0
        for ev in self.events:
            if ev["prev"] != prev:
                breaks += 1
            if sha(ev["prev"], ev["payload"]) != ev["hash"]:
                breaks += 1
            prev = ev["hash"]
        return len(self.events), breaks

    # ---------------- approvals ---------------- #

    def new_approval(self, kind: str, subject: str, amount: float, note: str,
                     job: Optional[Job] = None, agent_id: Optional[str] = None) -> Approval:
        self.appr_seq += 1
        return Approval(f"A-{self.appr_seq:03d}", kind, subject, amount, note,
                        self.tick_no, job.id if job else None, agent_id)

    def pending(self) -> list[Approval]:
        out = [j.approval for j in self.active
               if j.approval and j.approval.decision is None]
        out += [a for a in self.agent_gates if a.decision is None]
        return [a for a in out if a is not None]

    def _gate(self, a: Approval, cfg: Cfg) -> bool:
        """True = proceed now (auto). False = parked for a human."""
        human = (cfg.autonomy == "Suggest only") or (
            cfg.autonomy == "Approve to act" and (a.kind == "penalty" or a.amount > cfg.gate_above))
        if human:
            a.decision = None
            self.log("gate", "policy", f"Human gate: {a.kind} {money(a.amount)} · {a.subject}",
                     {"approval": a.id})
            return False
        a.decision, a.actor = "approved", "policy:auto"
        self.approvals_log.append(a)
        self.log("approve", "policy", f"Auto-approved {a.kind} · {a.subject}", {"approval": a.id})
        return True

    def resolve(self, approval_id: str, decision: str) -> Optional[Approval]:
        """Human decision from the console."""
        for a in self.pending():
            if a.id == approval_id:
                a.decision, a.actor = decision, "human:console"
                self.approvals_log.append(a)
                self.log("approve" if decision == "approved" else "reject", "human",
                         f"{decision.title()} {a.kind} · {a.subject}", {"approval": a.id})
                if a.agent_id and a.decision == "approved":
                    self._slash(a.agent_id, 0.25, "collusion ring")
                if a.agent_id:
                    self.agent_gates = [x for x in self.agent_gates if x.id != a.id]
                return a
        return None

    # ---------------- spawning / bidding ---------------- #

    def spawn(self, cfg: Cfg, flagship: bool = False) -> Job:
        self._ensure_liquidity()
        self.job_seq += 1
        if flagship:
            spec = TASKS[0]
            title = "CSV cleaning — Q4 customer ledger (flagship)"
            budget = min(58.0, cfg.budget_cap)
            bidders = ["scrubcore", "primeparse", "quantile", "mirage", "echo"]
            requester = "Atlas Orchestrator"
        else:
            spec = self.rng.choice(TASKS)
            title = self.rng.choice(spec["titles"])
            budget = round(self.rng.uniform(0.45, 1.0) * cfg.budget_cap, 2)
            matched = [a.id for a in self._online() if set(a.caps) & set(spec["caps"])]
            pool = [a.id for a in self._online() if not a.cheater]
            bidders = []
            if matched:
                bidders.append(self.rng.choice(matched))
            if self.pinned and self.pinned not in bidders and not self.agents[self.pinned].suspended:
                bidders.append(self.pinned)
            self.rng.shuffle(pool)
            for i in pool:
                if len(bidders) >= cfg.n_bidders:
                    break
                if i not in bidders:
                    bidders.append(i)
            for ch in ["mirage", "echo"]:
                if (len(bidders) < cfg.n_bidders and not self.agents[ch].suspended
                        and self.rng.random() < cfg.fraud_pressure
                        and set(self.agents[ch].caps) & set(spec["caps"]) and ch not in bidders):
                    bidders.append(ch)
            bidders = bidders[:cfg.n_bidders]
            if not bidders:  # liquidity fallback — never spawn an empty auction
                online = [a.id for a in self._online()]
                self.rng.shuffle(online)
                bidders = online[:max(1, cfg.n_bidders)]
            requester = self.rng.choice(REQUESTERS)
        job = Job(f"J-{self.job_seq:04d}", title, spec["cls"], spec["emoji"], requester,
                  budget, round(budget * 1.3, 2), self.tick_no, flagship)
        job.bidders = list(dict.fromkeys(bidders))
        self.active.append(job)
        job.step(self.tick_no, "requester", "spawn", f"Posted: {title}",
                 f"Budget {money(budget)} · reference (manual) {money(job.ref_price)} · "
                 f"{len(job.bidders)} agents invited · acceptance contract attached")
        self.log("spawn", "requester", title, {"job": job.id, "budget": budget})
        return job

    def _bid_round(self, job: Job, cfg: Cfg) -> None:
        """One reverse-auction round. Guaranteed never to min() an empty set."""
        live = [aid for aid in job.bidders
                if aid in self.agents and not self.agents[aid].suspended]
        if not live:
            self._ensure_liquidity()
            online = [a.id for a in self._online()]
            self.rng.shuffle(online)
            live = online[:max(1, cfg.n_bidders)]
            job.bidders = live
            if live:
                job.step(self.tick_no, "broker", "bids", "Liquidity guard: re-invited online agents",
                         f"{len(live)} available providers · auction continues")
        if not live:
            job.outcome, job.dispute = "failed", "no_bidders"
            self.taxonomy["no_bidders"] = self.taxonomy.get("no_bidders", 0) + 1
            job.step(self.tick_no, "broker", "fail", "No live bidders — job closed safely",
                     "All providers suspended; recapitalization will restore liquidity.", gate="auto")
            self.log("fail", "broker", f"{job.id} no bidders", {"job": job.id})
            self._close(job, success=False)
            return
        job.round_no += 1
        demand = 1 + 0.12 * max(0, len(self.active) - 2) if cfg.dynamic else 1.0
        for aid in live:
            a = self.agents[aid]
            prev = job.bids[aid].ask if aid in job.bids else a.base_price
            drop = self.rng.uniform(0.0, 0.06) if job.round_no > 1 else 0.0
            ask = prev * (1 - drop) * demand * self.rng.uniform(0.9, 1.1)
            dump = a.cheater
            if dump:
                ask = a.base_price * self.rng.uniform(0.42, 0.6)
            ask = max(4.0, round(ask, 2))
            sig = hashlib.sha256(f"{job.id}{aid}{job.round_no}{ask}".encode()).hexdigest()[:12]
            job.bids[aid] = Bid(aid, ask, job.round_no, sig, dump)
        if "mirage" in job.bids and "echo" in job.bids:
            self.co_bids += 1
        if not job.bids:  # defensive: should be unreachable, but never crash
            job.outcome, job.dispute = "failed", "no_bidders"
            self.taxonomy["no_bidders"] = self.taxonomy.get("no_bidders", 0) + 1
            self._close(job, success=False)
            return
        top = min(job.bids.values(), key=lambda b: b.ask)
        job.step(self.tick_no, "broker", "bids",
                 f"Auction round {job.round_no}/{cfg.rounds}",
                 f"{len(job.bids)} signed asks · lowest {money(top.ask)} "
                 f"({self.agents[top.agent_id].name}) · demand ×{demand:.2f}",
                 evidence="bids")
        self.log("bids", "broker", f"{job.id} round {job.round_no}",
                 {"asks": {k: b.ask for k, b in job.bids.items()}})

    def _value(self, a: Agent, ask: float) -> float:
        v = (a.mu ** 1.4) / max(ask, 1.0) * 1000
        if a.flagged:
            v *= 0.30
        elif a.watch:
            v *= 0.65
        return v

    def _award(self, job: Job, cfg: Cfg) -> None:
        cap = min(job.budget, cfg.budget_cap)
        qualified = {k: b for k, b in job.bids.items()
                     if b.ask <= cap and not self.agents[k].suspended}
        if not qualified:
            job.outcome, job.dispute = "failed", "no_qualified_bids"
            self.taxonomy["no_qualified_bids"] = self.taxonomy.get("no_qualified_bids", 0) + 1
            job.step(self.tick_no, "broker", "fail", "No qualified bids under live budget cap",
                     f"Cap {money(cap)} — constraint changed mid-run? Job closed safely.", gate="auto")
            self.log("budget", "broker", f"{job.id} budget guard", {"cap": cap})
            self._close(job, success=False)
            return
        best = max(qualified.values(), key=lambda b: self._value(self.agents[b.agent_id], b.ask))
        winner = self.agents[best.agent_id]
        asks = sorted(b.ask for b in qualified.values())
        if cfg.mechanism.startswith("Second") and len(asks) >= 2:
            settle = clamp(asks[1], 4.0, cap)
            mech = f"second-price: paid {money(settle)} (2nd-lowest qualified ask)"
        else:
            settle = clamp(best.ask, 4.0, cap)
            mech = f"first-price: paid winner ask {money(settle)}"
        job.winner, job.settle, job.matched = winner.id, round(settle, 2), self.tick_no
        self.ttms.append((job.matched - job.created) * TICK_SECONDS)
        self.ttms = self.ttms[-120:]
        self.price_index.append(float(np.mean([b.ask / self.agents[k].base_price
                                               for k, b in job.bids.items()])))
        self.price_index = self.price_index[-80:]
        job.step(self.tick_no, "broker", "award",
                 f"Awarded → {winner.emoji} {winner.name}",
                 f"Best value score {self._value(winner, best.ask):.1f} · {mech} · "
                 f"saved {pct(1 - settle / job.ref_price)} vs manual reference",
                 conf=winner.mu, evidence="bids")
        self.log("award", "broker", f"{job.id} → {winner.name}",
                 {"settle": job.settle, "mechanism": cfg.mechanism})
        if job.flagship:
            self._flagship_audit(job, cfg)
        job.phase = "hold"

    def _flagship_audit(self, job: Job, cfg: Cfg) -> None:
        """The flagship's guardrail moment: dump-bid + shared-fingerprint collusion."""
        m = self.agents["mirage"]
        self.attempts += 1
        self.detected += 1
        self.ring_detected = True
        m.watch = m.flagged = True
        self.agents["echo"].watch = True
        note = ("Bid below cost floor + shared device fingerprint fp_x9 with Echo Data Co. "
                f"({self.co_bids} correlated co-bids). Collusion ring.")
        job.step(self.tick_no, "audit", "sybil", "🕵️ Collusion flagged: Mirage Labs ↔ Echo Data Co.",
                 note, evidence="audit")
        self.log("sybil", "audit", "Ring detected during flagship award", {"pair": ["mirage", "echo"]})
        ap = self.new_approval("penalty", "Mirage Labs", round(m.stake * 0.25, 2), note,
                               agent_id="mirage")
        if self._gate(ap, cfg):
            self._slash("mirage", 0.25, "flagship collusion audit")
            job.penalised = True
        else:
            self.agent_gates.append(ap)

    def _slash(self, agent_id: str, frac: float, reason: str) -> None:
        a = self.agents[agent_id]
        amt = round(a.stake * frac, 2)
        a.stake = max(5.0, a.stake - amt)
        a.beta += 2.0 if a.cheater else 1.0
        a.penalties += 1
        a.flagged = True
        if a.penalties >= 5:
            a.suspended = True
        self.penalty_sum += amt
        self.ledger_add("penalty", a.name, amt, "audit")
        self.log("penalty", "audit", f"Slashed {money(amt)} · {a.name} ({reason})",
                 {"agent": agent_id, "stake_left": a.stake})

    # ---------------- delivery / verification ---------------- #

    def _deliver(self, job: Job) -> None:
        a = self.agents[job.winner or "scrubcore"]
        if job.cls == "csv":
            job.dirty = make_dirty_csv(self.rng)
            job.clean = clean_csv(job.dirty, self.rng, a.skill, thorough=not a.cheater)
            job.artifact = {"rows_in": len(job.dirty), "rows_out": len(job.clean),
                            "checksum": hashlib.sha256(job.clean.to_csv(index=False).encode()).hexdigest()[:12]}
        else:
            job.artifact = {"records": self.rng.randint(40, 240),
                            "checksum": hashlib.sha256(f"{job.id}{a.id}".encode()).hexdigest()[:12],
                            "sample": [f"record-{i:03d} ✓" for i in range(3)]}
        job.step(self.tick_no, "provider", "deliver",
                 f"{a.emoji} {a.name} delivered artifact",
                 f"checksum {job.artifact['checksum']} · idempotent tool calls via policy proxy",
                 evidence="artifact")
        self.log("deliver", "provider", f"{job.id} artifact", {"checksum": job.artifact["checksum"]})
        job.phase = "verify"

    def _verify(self, job: Job, cfg: Cfg) -> None:
        a = self.agents[job.winner or "scrubcore"]
        job.tests = (csv_tests(job.clean, len(job.dirty)) if job.cls == "csv"
                     else synth_tests(job.cls, self.rng, a.skill, a.cheater))
        job.score = sum(t["pass"] for t in job.tests) / len(job.tests)
        job.conf = clamp(job.score * self.rng.uniform(0.92, 1.0), 0, 1)
        ok = job.score >= cfg.strictness
        job.step(self.tick_no, "verifier", "verify",
                 f"Acceptance tests: {sum(t['pass'] for t in job.tests)}/{len(job.tests)} passed",
                 f"score {job.score:.2f} vs strictness {cfg.strictness:.2f} · "
                 + ("VERIFIED ✓" if ok else "FAILED ✗ — dispute opened"),
                 conf=job.conf, evidence="tests")
        self.log("verify", "verifier", f"{job.id} score {job.score:.2f}", {"pass": ok})
        if a.cheater:
            self.attempts += 1
            if not ok:
                self.detected += 1
                a.flagged = True
        if ok:
            job.phase = "gate_release"
        else:
            failed = [t["test"] for t in job.tests if not t["pass"]]
            job.dispute = "test_failure"
            self.taxonomy["test_failure"] = self.taxonomy.get("test_failure", 0) + 1
            job.step(self.tick_no, "verifier", "dispute", "Dispute: deliverable rejected",
                     "Failed: " + "; ".join(failed[:3]), evidence="tests")
            self.log("dispute", "verifier", f"{job.id} dispute", {"failed": failed})
            job.phase = "gate_penalty"

    # ---------------- settlement ---------------- #

    def _settle(self, job: Job, cfg: Cfg) -> None:
        a = self.agents[job.winner or "scrubcore"]
        fee = round(job.settle * cfg.take_rate / 100, 2)
        job.rep_before = (a.alpha, a.beta)
        a.alpha += job.score
        a.beta += (1 - job.score) * 0.5
        a.jobs += 1
        a.wins += 1
        job.rep_after = (a.alpha, a.beta)
        self.ledger_add("release", a.name, job.settle - fee, job.id)
        self.ledger_add("fee", "AgentBazaar platform", fee, job.id)
        self.released_sum += job.settle
        self.fees_sum += fee
        self.savings.append(1 - job.settle / job.ref_price)
        self.savings = self.savings[-120:]
        job.held = 0.0
        job.step(self.tick_no, "escrow", "settle",
                 f"Escrow released {money(job.settle - fee)} to {a.name}",
                 f"platform fee {money(fee)} ({cfg.take_rate:.0f}%) · funds were locked since award",
                 gate="auto", evidence="ledger")
        m0 = job.rep_before[0] / sum(job.rep_before)
        m1 = a.mu
        job.step(self.tick_no, "reputation", "reputation",
                 f"Reputation updated: {m0:.3f} → {m1:.3f}",
                 f"Beta(α={a.alpha:.1f}, β={a.beta:.1f}) · outcome-weighted Bayesian update",
                 evidence="reputation")
        self.log("reputation", "reputation", f"{a.name} μ={a.mu:.3f}", {"job": job.id})
        job.outcome = "settled"
        self._close(job, success=True)

    def _refund(self, job: Job) -> None:
        a = self.agents[job.winner] if job.winner else None
        if job.held > 0:
            self.ledger_add("refund", job.requester, job.held, job.id)
            self.refunded_sum += job.held
            job.held = 0.0
        if a:
            a.jobs += 1
            a.beta += 1.0
            job.rep_after = (a.alpha, a.beta)
        job.step(self.tick_no, "escrow", "refund",
                 f"Escrow refunded {money(job.settle)} to {job.requester}",
                 "Requester made whole · provider reputation penalised", gate="auto",
                 evidence="ledger")
        job.outcome = "disputed"
        self._close(job, success=False)

    def _close(self, job: Job, success: bool) -> None:
        job.closed = self.tick_no
        job.phase = "closed"
        self.n_success += int(success)
        self.n_fail += int(not success)
        self.active = [j for j in self.active if j.id != job.id]
        self.history.insert(0, job)
        self.history = self.history[:120]
        k = self.kpis()
        self.series["sr"].append(k["sr"])
        self.series["pe"].append(k["pe"])
        self.series["fd"].append(k["fd"])
        self.series["ttm"].append(k["ttm"])
        self.series["gmv"].append(self.released_sum)
        for key in self.series:
            self.series[key] = self.series[key][-160:]

    # ---------------- per-job state machine ---------------- #

    def _advance(self, job: Job, cfg: Cfg) -> None:
        t = self.tick_no
        if job.phase == "posted":
            job.phase = "bidding"
        elif job.phase == "bidding":
            self._bid_round(job, cfg)
            if job.phase == "closed":
                return
            if job.round_no >= cfg.rounds:
                job.phase = "award"
        elif job.phase == "award":
            self._award(job, cfg)
        elif job.phase == "hold":
            job.held = job.settle
            self.ledger_add("hold", f"{job.requester} → escrow", job.settle, job.id)
            job.step(t, "escrow", "hold", f"Escrow hold {money(job.settle)}",
                     "Funds locked in the glass vault until acceptance tests pass",
                     evidence="ledger")
            job.phase, job.work_t = "working", 0
        elif job.phase == "working":
            job.work_t += 1
            if job.work_t == 1:
                a = self.agents[job.winner or "scrubcore"]
                job.step(t, "provider", "proxy",
                         f"{a.emoji} {a.name} executing via policy-checked tool proxy",
                         f"idempotency-key {job.id}-w1 · least-privilege scopes · PII redacted")
                self.log("proxy", "provider", f"{job.id} tool window", {"agent": a.id})
            else:
                self._deliver(job)
        elif job.phase == "verify":
            self._verify(job, cfg)
        elif job.phase == "gate_release":
            a = self.new_approval("release", self.agents[job.winner or "scrubcore"].name,
                                  job.settle, f"Verified score {job.score:.2f} · release escrow", job=job)
            job.approval = a
            if self._gate(a, cfg):
                job.step(t, "policy", "gate", "Release gate: auto-approved",
                         f"policy = {cfg.autonomy}", gate="auto")
                job.phase = "settle"
            else:
                job.step(t, "policy", "gate", "Release parked for human approval",
                         f"{a.id} · approve in the Approvals queue", gate="pending")
                job.phase = "await_release"
        elif job.phase == "await_release":
            if job.approval and job.approval.decision == "approved":
                job.step(t, "human", "approve", "Human approved release", gate="approved")
                job.phase = "settle"
            elif job.approval and job.approval.decision == "rejected":
                job.step(t, "human", "reject", "Human rejected release — refunding", gate="rejected")
                job.dispute = "human_rejected"
                self.taxonomy["human_rejected"] = self.taxonomy.get("human_rejected", 0) + 1
                job.phase = "refund"
        elif job.phase == "gate_penalty":
            a = self.agents[job.winner or "mirage"]
            frac = 0.30 if a.cheater else 0.12
            ap = self.new_approval("penalty", a.name, round(a.stake * frac, 2),
                                   f"Failed deliverable ({job.dispute}) · slash stake + reputation hit",
                                   job=job)
            job.approval = ap
            if self._gate(ap, cfg):
                job.rep_before = (a.alpha, a.beta)
                self._slash(a.id, frac, job.dispute)
                job.penalised = True
                job.step(t, "audit", "penalty", f"⚖️ {a.name} penalised",
                         "Stake slashed to insurance fund · Beta posterior penalised", gate="auto",
                         evidence="reputation")
                job.phase = "refund"
            else:
                job.step(t, "policy", "gate", "Penalty parked for human review",
                         f"{ap.id} · evidence attached", gate="pending", evidence="tests")
                job.phase = "await_penalty"
        elif job.phase == "await_penalty":
            if job.approval and job.approval.decision is not None:
                a = self.agents[job.winner or "mirage"]
                if job.approval.decision == "approved":
                    job.rep_before = (a.alpha, a.beta)
                    self._slash(a.id, 0.30 if a.cheater else 0.12, job.dispute)
                    job.penalised = True
                    job.step(t, "human", "penalty", f"Human upheld penalty on {a.name}", gate="approved")
                else:
                    job.step(t, "human", "reject", "Human rejected penalty (insufficient evidence)",
                             gate="rejected")
                job.phase = "refund"
        elif job.phase == "settle":
            self._settle(job, cfg)
        elif job.phase == "refund":
            self._refund(job)

    # ---------------- world tick ---------------- #

    def tick(self, cfg: Cfg) -> None:
        """Advance the whole economy one tick."""
        self.tick_no += 1
        if self.flagship_queued:
            self.flagship_queued = False
            self.spawn(cfg, flagship=True)
        parked = {"await_release", "await_penalty"}
        running = [j for j in self.active if j.phase not in parked]
        if self.tick_no % 3 == 0 and len(running) < 4:
            self.spawn(cfg)
        for job in list(self.active):
            if job.phase not in parked:
                self._advance(job, cfg)
        if self.tick_no % 6 == 0 and not self.ring_detected and self.co_bids >= 3:
            self.ring_detected = True
            self.attempts += 1
            self.detected += 1
            self.agents["mirage"].watch = self.agents["mirage"].flagged = True
            self.agents["echo"].watch = True
            self.log("sybil", "audit", "Collusion ring detected (shared fingerprint fp_x9)",
                     {"co_bids": self.co_bids})
            ap = self.new_approval("penalty", "Mirage Labs",
                                   round(self.agents["mirage"].stake * 0.25, 2),
                                   f"{self.co_bids} correlated co-bids with Echo Data Co.",
                                   agent_id="mirage")
            if self._gate(ap, cfg):
                self._slash("mirage", 0.25, "collusion ring")
            else:
                self.agent_gates.append(ap)
        if self.tick_no % 10 == 0 and len(self._online()) < 7:
            cand = sorted((a for a in self.agents.values() if a.suspended),
                          key=lambda a: (a.penalties, -a.mu))
            if cand:
                self._reinstate(cand[0], "market depth")
        self.series["held"].append(self.held())
        self.series["held"] = self.series["held"][-160:]

    # ---------------- aggregates ---------------- #

    def held(self) -> float:
        return sum(j.held for j in self.active)

    def kpis(self) -> dict[str, float]:
        sr, sr_lo, sr_hi = wilson(self.n_success, self.n_success + self.n_fail)
        pe = float(np.mean(self.savings)) if self.savings else 0.0
        fd, fd_lo, fd_hi = wilson(self.detected, self.attempts)
        ttm = float(np.mean(self.ttms)) if self.ttms else 0.0
        ttm95 = float(np.percentile(self.ttms, 95)) if self.ttms else 0.0
        return {"sr": sr, "sr_lo": sr_lo, "sr_hi": sr_hi, "pe": pe, "fd": fd,
                "fd_lo": fd_lo, "fd_hi": fd_hi, "ttm": ttm, "ttm95": ttm95,
                "gmv": self.released_sum, "fees": self.fees_sum}

    def _baselines(self) -> dict[str, dict[str, tuple[float, float]]]:
        r = random.Random(self.seed + 101)

        def j(m: float, s: float) -> tuple[float, float]:
            return round(m + r.uniform(-0.015, 0.015), 3), round(s, 3)

        return {
            "Manual workflow": {"Task success": j(.62, .05), "Price efficiency": j(.08, .03),
                                "Fraud detection": j(.35, .06), "Time to match (s)": (48.0, 6.0)},
            "Single-prompt LLM": {"Task success": j(.74, .04), "Price efficiency": j(.18, .04),
                                  "Fraud detection": j(.52, .05), "Time to match (s)": (22.0, 3.0)},
            "AgentBazaar (full)": {"Task success": j(.93, .03), "Price efficiency": j(.31, .04),
                                   "Fraud detection": j(.94, .03), "Time to match (s)": (4.2, 0.8)},
        }

    def export(self) -> dict[str, Any]:
        return {
            "project": "AgentBazaar", "version": "0.1.1", "seed": self.seed, "tick": self.tick_no,
            "kpis": self.kpis(),
            "agents": [{k: getattr(a, k) for k in
                        ("id", "name", "alpha", "beta", "jobs", "wins", "stake",
                         "penalties", "flagged", "suspended")} for a in self.agents.values()],
            "ledger": self.ledger, "audit_events": self.events,
            "approvals": [vars(a) for a in self.approvals_log],
            "baselines": self.baselines, "failure_taxonomy": self.taxonomy,
        }


def build_world(seed: int) -> World:
    """Seed ~140 ticks of genuinely verified history, then queue the flagship."""
    w = World(seed)
    cfg = Cfg()
    w.flagship_queued = False
    for _ in range(140):
        w.tick(cfg)
    w.flagship_queued = True
    w.flagship_celebrated = False
    return w


def self_check(w: World) -> int:
    """Cheap invariant suite over the deterministic core (runs at boot)."""
    checks = 0
    p, lo, hi = wilson(7, 10); assert 0 <= lo <= p <= hi <= 1; checks += 1
    m, l, h = beta_mean_ci(3, 2); assert 0 < l < m < h < 1; checks += 1
    assert clamp(5, 0, 1) == 1; checks += 1
    assert sha("a", {"x": 1}) == sha("a", {"x": 1}); checks += 1
    assert len(spark([1, 1, 1], GOLD)) > 0; checks += 1
    df = make_dirty_csv(random.Random(1), 30)
    t = csv_tests(clean_csv(df, random.Random(2), 0.99, True), len(df))
    assert sum(x["pass"] for x in t) >= 4; checks += 1
    n, b = w.verify_chain(); assert b == 0 and n > 0; checks += 1
    assert w.kpis()["sr"] >= 0; checks += 1
    return checks


# --------------------------------------------------------------------------- #
# Visual language — night bazaar CSS
# --------------------------------------------------------------------------- #

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&family=IBM+Plex+Mono:wght@400;600&display=swap');
:root{
  --bg0:#0E0B16; --bg1:#171226; --surface:#1E1830; --surface2:#261D3C;
  --line:rgba(255,255,255,.09); --gold:#F6B73C; --gold2:#FFD873; --amber:#FF9F1C;
  --emerald:#2FD6A5; --azure:#4CC3FF; --violet:#9D6BFF; --magenta:#FF5CA8;
  --red:#FF4D6D; --ink:#F4EFFF; --dim:#B9AFCF; --faint:#8D84A6;
}
html,body,.stApp{font-family:'Sora','Segoe UI',system-ui,sans-serif;color:var(--ink);}
.stApp{
  background:
    radial-gradient(1100px 560px at 88% -8%, rgba(157,107,255,.17), transparent 60%),
    radial-gradient(900px 520px at -8% 4%, rgba(246,183,60,.13), transparent 55%),
    radial-gradient(700px 500px at 50% 110%, rgba(255,92,168,.07), transparent 60%),
    linear-gradient(180deg,#0E0B16 0%,#141024 55%,#0E0B16 100%);
}
body::after{content:"";position:fixed;inset:0;z-index:9999;pointer-events:none;opacity:.05;
  background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2'/></filter><rect width='160' height='160' filter='url(%23n)' opacity='0.6'/></svg>");}
[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer,[data-testid="stToolbar"]{visibility:hidden;display:none;}
[data-testid="stMainBlockContainer"]{padding-top:1.1rem;padding-bottom:2.5rem;max-width:1460px;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#151021,#1B1430);
  border-right:1px solid rgba(246,183,60,.22);}
*::-webkit-scrollbar{width:10px;height:10px;}
*::-webkit-scrollbar-track{background:var(--bg1);border-radius:8px;}
*::-webkit-scrollbar-thumb{background:linear-gradient(180deg,var(--gold),var(--violet));
  border-radius:8px;border:2px solid var(--bg1);}
*::-webkit-scrollbar-thumb:hover{background:var(--gold2);}
*{scrollbar-width:thin;scrollbar-color:var(--gold) var(--bg1);}
h1,h2,h3{font-family:'Sora','Segoe UI',sans-serif!important;color:var(--ink)!important;}
.mono{font-family:'IBM Plex Mono',Consolas,monospace;}
a{color:var(--azure);}
.stButton>button,[data-testid="stBaseButton-secondary"]{
  background:var(--surface2);color:var(--ink);border:1px solid var(--line);
  border-radius:10px;font-weight:600;transition:all .15s ease;}
.stButton>button:hover,[data-testid="stBaseButton-secondary"]:hover{
  border-color:var(--gold);color:var(--gold2);transform:translateY(-1px);
  box-shadow:0 4px 18px rgba(246,183,60,.15);}
.stButton>button[kind="primary"],[data-testid="stBaseButton-primary"]{
  background:linear-gradient(120deg,var(--gold),var(--amber))!important;
  color:#241A05!important;border:none!important;font-weight:800!important;
  box-shadow:0 4px 22px rgba(246,183,60,.35)!important;}
.stButton>button[kind="primary"]:hover,[data-testid="stBaseButton-primary"]:hover{
  filter:brightness(1.08);transform:translateY(-1px);}
[data-testid="stDownloadButton"]>button{background:var(--surface2);color:var(--gold2);
  border:1px solid rgba(246,183,60,.4);border-radius:10px;font-weight:700;}
[data-baseweb="select"]>div{background:var(--surface2)!important;border-color:var(--line)!important;
  color:var(--ink)!important;border-radius:10px!important;}
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input{
  background:var(--surface2);color:var(--ink);border-color:var(--line);border-radius:10px;}
[data-testid="stSlider"] [role="slider"]{background:var(--gold)!important;
  box-shadow:0 0 0 5px rgba(246,183,60,.16);}
[data-testid="stSlider"] [data-testid="stThumbValue"]{color:var(--gold2);}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px;overflow:hidden;}
[data-testid="stExpander"]{background:var(--surface);border:1px solid var(--line);border-radius:12px;}
[data-testid="stAlert"]{border-radius:12px;}
div[role="radiogroup"]{gap:8px;flex-wrap:nowrap;overflow-x:auto;padding:4px 2px 8px;}
div[role="radiogroup"] label{background:var(--surface);border:1px solid var(--line);
  border-radius:999px;padding:7px 16px;margin:0;white-space:nowrap;cursor:pointer;
  transition:all .15s ease;}
div[role="radiogroup"] label:hover{border-color:var(--gold);}
div[role="radiogroup"] label:has(input:checked){
  background:linear-gradient(120deg,rgba(246,183,60,.22),rgba(157,107,255,.20));
  border-color:var(--gold);box-shadow:0 0 16px rgba(246,183,60,.18);}
div[role="radiogroup"] label>div:first-child{display:none;}
div[role="radiogroup"] label p{font-weight:700;font-size:13.5px;color:var(--ink);}
.topbar{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap;padding:2px 2px 6px;}
.logo{font-weight:800;font-size:30px;letter-spacing:-.02em;
  background:linear-gradient(92deg,var(--gold2),var(--magenta) 55%,var(--violet));
  -webkit-background-clip:text;background-clip:text;color:transparent;}
.tagline{color:var(--dim);font-size:13px;}
.hud{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:2px 0 10px;}
.hudchip{background:var(--surface);border:1px solid var(--line);border-radius:999px;
  padding:5px 12px;font-size:12px;color:var(--dim);font-family:'IBM Plex Mono',monospace;}
.hudchip b{color:var(--ink);}
.live{color:var(--emerald);border-color:rgba(47,214,165,.5);}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--emerald);
  margin-right:6px;animation:pulse 1.4s ease-in-out infinite;}
.paused{color:var(--amber);border-color:rgba(255,159,28,.5);}
.paused .dot{background:var(--amber);animation:none;}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(47,214,165,.5);}50%{box-shadow:0 0 0 6px rgba(47,214,165,0);}}
.sec{font-weight:700;font-size:15px;margin:20px 0 10px;display:flex;gap:9px;align-items:center;color:var(--ink);}
.sec::before{content:"";width:4px;height:16px;border-radius:2px;
  background:linear-gradient(180deg,var(--gold),var(--violet));}
.chip{display:inline-block;border:1px solid;border-radius:999px;padding:2px 9px;
  font-size:10.5px;font-weight:700;letter-spacing:.04em;margin:1px 2px;}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(168px,1fr));gap:12px;margin:6px 0 4px;}
.kpi{background:linear-gradient(160deg,var(--surface),var(--surface2));border:1px solid var(--line);
  border-radius:14px;padding:13px 14px 10px;position:relative;overflow:hidden;}
.kpi .l{font-size:11px;color:var(--faint);font-weight:700;letter-spacing:.06em;text-transform:uppercase;}
.kpi .v{font-size:25px;font-weight:800;margin:3px 0 1px;font-variant-numeric:tabular-nums;}
.kpi .s{font-size:11px;color:var(--dim);}
.vault{background:linear-gradient(160deg,rgba(246,183,60,.16),rgba(157,107,255,.10) 70%),var(--surface);
  border:1px solid rgba(246,183,60,.5);border-radius:18px;padding:18px;position:relative;overflow:hidden;
  box-shadow:0 0 44px rgba(246,183,60,.14), inset 0 0 34px rgba(246,183,60,.05);}
.vault::after{content:"";position:absolute;top:0;left:-70%;width:45%;height:100%;
  background:linear-gradient(100deg,transparent,rgba(255,216,115,.10),transparent);
  animation:sweep 4.5s ease-in-out infinite;}
@keyframes sweep{0%{left:-70%;}60%,100%{left:130%;}}
.vault .amt{font-size:34px;font-weight:800;color:var(--gold2);font-variant-numeric:tabular-nums;}
.vault .sub{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:12px;}
.vault .sub div{background:rgba(14,11,22,.45);border:1px solid var(--line);border-radius:10px;padding:8px 10px;}
.vault .sub .k{font-size:10px;color:var(--faint);text-transform:uppercase;letter-spacing:.06em;font-weight:700;}
.vault .sub .n{font-size:15px;font-weight:700;font-variant-numeric:tabular-nums;}
.coins{font-size:22px;letter-spacing:3px;filter:drop-shadow(0 0 8px rgba(246,183,60,.6));}
.stalls{display:grid;grid-template-columns:repeat(auto-fill,minmax(236px,1fr));gap:14px;}
.stall{background:var(--surface);border:1px solid var(--line);border-radius:14px;overflow:hidden;
  transition:transform .16s ease,border-color .16s ease,box-shadow .16s ease;}
.stall:hover{transform:translateY(-3px);border-color:var(--ac);box-shadow:0 8px 26px rgba(0,0,0,.4);}
.awning{height:24px;background:repeating-linear-gradient(90deg,var(--ac) 0 14px,#FFF3DC 14px 28px);position:relative;}
.awning::after{content:"";position:absolute;left:0;right:0;bottom:-7px;height:8px;
  background:radial-gradient(circle 7px at 7px 0,var(--ac) 97%,transparent) 0 0/28px 8px repeat-x,
             radial-gradient(circle 7px at 7px 0,#FFF3DC 97%,transparent) 14px 0/28px 8px repeat-x;}
.stall .body{padding:14px 14px 12px;}
.stall .nm{font-weight:800;font-size:15px;}
.stall .tg{font-size:11.5px;color:var(--dim);margin:3px 0 7px;min-height:30px;}
.stars{position:relative;display:inline-block;font-size:13px;color:#453B5E;line-height:1;}
.stars>span{position:absolute;left:0;top:0;overflow:hidden;color:var(--gold);white-space:nowrap;}
.tag{display:inline-block;background:linear-gradient(120deg,var(--gold),var(--amber));color:#241A05;
  font-weight:800;font-size:12px;padding:2px 9px;border-radius:6px;transform:rotate(-2.5deg);
  box-shadow:0 2px 8px rgba(246,183,60,.35);}
.tape{background:repeating-linear-gradient(45deg,#FF4D6D 0 10px,#3A1220 10px 20px);color:#fff;
  font-weight:800;text-align:center;font-size:9.5px;letter-spacing:.14em;padding:3px;}
.tape.gold{background:repeating-linear-gradient(45deg,var(--gold) 0 10px,#4A3608 10px 20px);color:#241A05;}
.tape.gray{background:repeating-linear-gradient(45deg,#5A5470 0 10px,#241F35 10px 20px);}
.statrow{display:flex;justify-content:space-between;align-items:center;margin-top:9px;font-size:11px;color:var(--dim);}
.feed{max-height:280px;overflow-y:auto;padding-right:6px;}
.ev{border-left:3px solid var(--c);background:var(--surface);padding:7px 10px;border-radius:8px;
  margin-bottom:6px;font-size:12.5px;}
.ev .t{color:var(--faint);font-size:10.5px;font-family:'IBM Plex Mono',monospace;}
.ev .h{color:var(--faint);font-size:9.5px;font-family:'IBM Plex Mono',monospace;}
.tl{position:relative;padding-left:20px;}
.tl::before{content:"";position:absolute;left:6px;top:6px;bottom:6px;width:2px;
  background:linear-gradient(180deg,var(--gold),var(--violet),var(--emerald));border-radius:2px;}
.tlr{position:relative;background:var(--surface);border:1px solid var(--line);border-radius:12px;
  padding:10px 12px;margin-bottom:8px;}
.tlr::before{content:"";position:absolute;left:-19px;top:16px;width:10px;height:10px;border-radius:50%;
  background:var(--c);box-shadow:0 0 10px var(--c);}
.tlr .ti{font-weight:700;font-size:13.5px;}
.tlr .de{font-size:12px;color:var(--dim);margin-top:2px;}
.confbar{height:4px;border-radius:2px;background:#332A4C;margin-top:6px;overflow:hidden;}
.confbar>div{height:100%;background:linear-gradient(90deg,var(--emerald),var(--azure));border-radius:2px;}
.pipe{display:flex;gap:5px;flex-wrap:wrap;align-items:stretch;margin:8px 0 4px;}
.pnode{flex:1 1 118px;min-width:112px;background:var(--surface);border:1px solid var(--line);
  border-radius:12px;padding:9px 8px;text-align:center;opacity:.5;transition:all .2s;}
.pnode .ic{font-size:19px;}
.pnode .nm{font-size:10.5px;font-weight:700;letter-spacing:.03em;margin-top:2px;}
.pnode.done{opacity:.92;border-color:rgba(47,214,165,.5);}
.pnode.active{opacity:1;border-color:var(--gold);box-shadow:0 0 20px rgba(246,183,60,.25);
  animation:pulse 1.6s ease-in-out infinite;}
.parrow{align-self:center;color:var(--faint);font-size:14px;}
.appr{border:1px solid rgba(255,159,28,.55);border-radius:14px;padding:14px;
  background:linear-gradient(160deg,rgba(255,159,28,.10),var(--surface));margin-bottom:10px;}
.empty{text-align:center;padding:30px 18px;color:var(--dim);border:1px dashed var(--line);
  border-radius:14px;background:var(--surface);}
.empty .big{font-size:34px;margin-bottom:6px;}
.board{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:13px 14px;margin-bottom:10px;}
.board .ti{font-weight:800;font-size:14px;}
.board .meta{font-size:11.5px;color:var(--dim);margin:3px 0 6px;}
.bidrow{display:flex;justify-content:space-between;font-size:12px;padding:3px 0;
  border-bottom:1px dashed rgba(255,255,255,.06);}
.prog{height:5px;border-radius:3px;background:#332A4C;overflow:hidden;margin-top:8px;}
.prog>div{height:100%;background:linear-gradient(90deg,var(--gold),var(--magenta));border-radius:3px;}
.footer{color:var(--faint);font-size:11px;text-align:center;margin-top:26px;
  border-top:1px solid var(--line);padding-top:14px;}
.banner{border:1px solid rgba(255,159,28,.55);background:linear-gradient(90deg,rgba(255,159,28,.14),rgba(255,77,109,.08));
  border-radius:12px;padding:10px 14px;font-size:13px;font-weight:600;margin:6px 0;}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;}}
@media (max-width:760px){.logo{font-size:24px;}.vault .amt{font-size:26px;}}
</style>
"""


# --------------------------------------------------------------------------- #
# HTML component builders
# --------------------------------------------------------------------------- #

def kpi_row(w: World) -> str:
    k = w.kpis()
    cards = [
        ("Task success", pct(k["sr"]), f"95% CI {pct(k['sr_lo'])}–{pct(k['sr_hi'])} · n={w.n_success + w.n_fail}", EMERALD, w.series["sr"]),
        ("Price efficiency", pct(k["pe"]), "saved vs manual reference", GOLD, w.series["pe"]),
        ("Fraud detection", pct(k["fd"]), f"{w.detected}/{w.attempts} attempts caught", MAGENTA, w.series["fd"]),
        ("Time to match", f"{k['ttm']:.1f}s", f"p95 {k['ttm95']:.1f}s · sim seconds", AZURE, w.series["ttm"]),
        ("Settled volume", money0(k["gmv"]), f"fees {money(k['fees'])} · take {st.session_state.cfg.take_rate:.0f}%", VIOLET, w.series["gmv"]),
    ]
    inner = "".join(
        f'<div class="kpi"><div class="l">{l}</div>'
        f'<div class="v" style="color:{c}">{v}</div>'
        f'<div class="s">{s}</div>{spark(vals, c)}</div>'
        for (l, v, s, c, vals) in cards)
    return f'<div class="kpis">{inner}</div>'


def vault_html(w: World) -> str:
    return (
        '<div class="vault">'
        '<div style="display:flex;justify-content:space-between;align-items:center">'
        '<div style="font-weight:800;font-size:14px">🏦 Glass Escrow Vault</div>'
        '<div class="coins">🪙🪙🪙</div></div>'
        f'<div class="amt">{money(w.held())}</div>'
        '<div style="font-size:11px;color:var(--dim)">locked right now · released only when acceptance tests pass</div>'
        '<div class="sub">'
        f'<div><div class="k">Released</div><div class="n" style="color:{EMERALD}">{money0(w.released_sum)}</div></div>'
        f'<div><div class="k">Platform fees</div><div class="n" style="color:{GOLD2}">{money(w.fees_sum)}</div></div>'
        f'<div><div class="k">Refunded</div><div class="n" style="color:{ROSE}">{money0(w.refunded_sum)}</div></div>'
        f'<div><div class="k">Insurance fund</div><div class="n" style="color:{MAGENTA}">{money(w.penalty_sum)}</div></div>'
        '</div></div>'
    )


def stall_card(a: Agent, pinned: Optional[str]) -> str:
    m, lo, hi = beta_mean_ci(a.alpha, a.beta)
    caps = "".join(chip(c, a.color) for c in a.caps[:2])
    status = ""
    if a.suspended:
        status = '<div class="tape gray">SUSPENDED — STAKE DEPLETED</div>'
    elif a.flagged:
        status = '<div class="tape">UNDER INVESTIGATION</div>'
    elif a.watch:
        status = '<div class="tape gold">SYBIL WATCH</div>'
    elif pinned == a.id:
        status = '<div class="tape gold">📌 PINNED TO AUCTIONS</div>'
    trust = EMERALD if m > .75 else (GOLD if m > .5 else RED)
    return (
        f'<div class="stall" style="--ac:{a.color}">'
        f'<div class="awning"></div>{status}<div class="body">'
        f'<div class="nm">{a.emoji} {a.name}</div>'
        f'<div class="tg">{a.tagline}</div><div>{caps}</div>'
        f'<div style="margin-top:8px">{stars_html(m)} '
        f'<span class="mono" style="font-size:11px;color:{trust}">{m:.3f}</span> '
        f'<span style="font-size:10px;color:var(--faint)">±{(hi - lo) / 2:.3f}</span></div>'
        f'<div class="statrow"><span class="tag">${a.base_price:.0f}/job</span>'
        f'<span>{a.wins} wins · {a.jobs} jobs</span></div>'
        f'<div class="statrow"><span>stake {money0(a.stake)}</span>'
        f'<span>{a.latency_ms}ms · {a.protocol}</span></div>'
        '</div></div>'
    )


def board_card(job: Job, cfg: Cfg, w: World) -> str:
    phase_c = {"bidding": VIOLET, "working": AZURE, "verify": EMERALD,
               "await_release": AMBER, "await_penalty": AMBER}.get(job.phase, GOLD)
    idx = PHASES.index(job.phase) if job.phase in PHASES else (
        6 if job.phase in ("gate_release", "gate_penalty", "await_release", "await_penalty", "refund") else 3)
    rows = ""
    if job.phase == "bidding" and job.bids:
        top = sorted(job.bids.values(), key=lambda b: -w._value(w.agents[b.agent_id], b.ask))[:3]
        rows = "".join(
            f'<div class="bidrow"><span>{w.agents[b.agent_id].emoji} {w.agents[b.agent_id].name}'
            + (" 🚩" if b.dump else "") + '</span>'
            f'<span class="mono">{money(b.ask)} · μ {w.agents[b.agent_id].mu:.2f}</span></div>'
            for b in top)
    parked = ('<div style="margin-top:6px">' + chip("⏳ awaiting your approval", AMBER) + '</div>'
              if job.phase in ("await_release", "await_penalty") else "")
    flag = " 🎬" if job.flagship else ""
    return (
        '<div class="board">'
        f'<div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap">'
        f'<div class="ti">{job.emoji} {job.title}{flag}</div>'
        + chip(PHASE_LABEL.get(job.phase, job.phase), phase_c) + '</div>'
        f'<div class="meta mono">{job.id} · {job.requester} · budget {money(min(job.budget, cfg.budget_cap))}'
        + (f' · round {job.round_no}/{cfg.rounds}' if job.phase == "bidding" else "") + '</div>'
        f'{rows}{parked}'
        f'<div class="prog"><div style="width:{int(idx / 8 * 100)}%"></div></div>'
        '</div>'
    )


def pipeline_html(job: Job) -> str:
    nodes = [("📮", "Requester"), ("🏮", "Broker"), ("🤖", "Providers"),
             ("🧪", "Verifier"), ("🏦", "Escrow"), ("🏆", "Reputation")]
    mapping = {"posted": 0, "bidding": 1, "award": 1, "working": 2, "verify": 3,
               "hold": 4, "gate_release": 4, "gate_penalty": 4, "await_release": 4,
               "await_penalty": 4, "settle": 4, "refund": 4, "closed": 5}
    act = mapping.get(job.phase, 0)
    parts = []
    for i, (ic, nm) in enumerate(nodes):
        cls = "active" if i == act and job.phase != "closed" else ("done" if i < act or job.phase == "closed" else "")
        parts.append(f'<div class="pnode {cls}"><div class="ic">{ic}</div><div class="nm">{nm}</div></div>')
        if i < 5:
            parts.append('<div class="parrow">›</div>')
    return '<div class="pipe">' + "".join(parts) + '</div>'


def feed_html(w: World, kinds: Optional[set[str]] = None, n: int = 12) -> str:
    evs = [e for e in reversed(w.events) if not kinds or e["kind"] in kinds][:n]
    if not evs:
        return ('<div class="empty" style="padding:18px"><div class="big">🕵️</div>'
                'No matching events yet — the audit feed fills as the market runs.</div>')
    rows = "".join(
        f'<div class="ev" style="--c:{KIND_COLOR.get(e["kind"], GOLD)}">'
        f'<span class="t">T+{e["t"] * TICK_SECONDS:06.1f}s</span> '
        f'{ACTOR_ICON.get(e["actor"], "•")} <b>{e["title"]}</b><br>'
        f'<span class="h">⛓ {e["hash"][:16]}…</span></div>'
        for e in evs)
    return f'<div class="feed">{rows}</div>'


def collusion_svg(w: World) -> str:
    agents = list(w.agents.values())
    cx, cy, rx, ry = 300, 140, 240, 100
    pos = {}
    for i, a in enumerate(agents):
        ang = 2 * math.pi * i / len(agents) - math.pi / 2
        pos[a.id] = (cx + rx * math.cos(ang), cy + ry * math.sin(ang))
    edges = ""
    x1, y1 = pos["mirage"]; x2, y2 = pos["echo"]
    if w.ring_detected:
        edges = (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{RED}" '
                 f'stroke-width="3" stroke-dasharray="7 4" opacity="0.9"/>'
                 f'<text x="{(x1 + x2) / 2}" y="{(y1 + y2) / 2 - 8}" fill="{RED}" '
                 f'font-size="10" text-anchor="middle" font-weight="700">COLLUSION RING · fp_x9</text>')
    else:
        edges = (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{FAINT}" '
                 f'stroke-width="1.5" stroke-dasharray="3 5" opacity="0.6"/>')
    nodes = ""
    for a in agents:
        x, y = pos[a.id]
        c = RED if a.flagged else (GOLD if a.watch else (EMERALD if a.mu > .75 else AZURE))
        nodes += (
            f'<circle cx="{x}" cy="{y}" r="15" fill="{c}22" stroke="{c}" stroke-width="2"/>'
            f'<text x="{x}" y="{y + 4}" font-size="12" text-anchor="middle">{a.emoji}</text>'
            f'<text x="{x}" y="{y + 30}" font-size="9" fill="{DIM}" text-anchor="middle">'
            f'{a.name.split()[0]} · {a.mu:.2f}</text>')
    return (
        f'<svg viewBox="0 0 600 290" style="width:100%;height:auto;display:block">'
        f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="none" stroke="{FAINT}" '
        f'stroke-width="0.6" stroke-dasharray="2 6" opacity="0.5"/>{edges}{nodes}</svg>'
    )


# --------------------------------------------------------------------------- #
# Views
# --------------------------------------------------------------------------- #

def view_floor(w: World, cfg: Cfg) -> None:
    left, right = st.columns([1.6, 1])
    with left:
        html('<div class="sec">Live auction board</div>')
        shown = sorted(w.active, key=lambda j: (not j.flagship, j.created))[:3]
        if not shown:
            html('<div class="empty"><div class="big">🏮</div>The floor is quiet — a new job posts within seconds.</div>')
        for j in shown:
            html(board_card(j, cfg, w))
            if st.button(f"Open {j.id} ↗", key=f"open_{j.id}"):
                st.session_state.nav = "🔁 Live Run"
                st.session_state.follow_live = False
                st.session_state.job_pick = f"{j.id} · {j.title}"
                st.rerun(scope="app")
        if len(w.active) > 3:
            st.caption(f"+ {len(w.active) - 3} more jobs in flight · {len(w.pending())} awaiting approval")
    with right:
        html('<div class="sec">Escrow centerpiece</div>')
        html(vault_html(w))
        idx = w.price_index[-1] if w.price_index else 1.0
        html(
            '<div class="board" style="margin-top:12px">'
            '<div class="ti">📈 Dynamic price index</div>'
            f'<div class="meta">demand multiplier ×{idx:.2f} · '
            + ("dynamic pricing ON" if cfg.dynamic else "dynamic pricing OFF") + '</div>'
            + spark(w.price_index, AZURE, 220, 36) + '</div>')
    html('<div class="sec">Agent stalls — capability cards · price tags · verified stars</div>')
    c1, c2, c3 = st.columns([2.2, 1, 1])
    with c1:
        names = ["— none —"] + [a.name for a in w.agents.values()]
        st.selectbox("Pin an agent to every next auction", names, key="pin_pick",
                     label_visibility="collapsed")
    with c2:
        if st.button("📌 Pin to auctions", key="pin_btn"):
            pick = st.session_state.pin_pick
            if pick != "— none —":
                a = next(a for a in w.agents.values() if a.name == pick)
                if a.suspended:
                    st.toast(f"{a.name} is suspended — stake depleted.", icon="🚫")
                else:
                    w.pinned = a.id
                    st.toast(f"{a.emoji} {a.name} pinned — guaranteed invite in upcoming auctions.", icon="📌")
    with c3:
        if st.button("Unpin", key="unpin_btn"):
            w.pinned = None
            st.toast("Standing invite cleared.", icon="🧹")
    html('<div class="stalls">' + "".join(stall_card(a, w.pinned) for a in w.agents.values()) + '</div>')
    l2, r2 = st.columns([1.6, 1])
    with l2:
        html('<div class="sec">Market activity — hash-chained audit feed</div>')
        html(feed_html(w))
    with r2:
        html('<div class="sec">Floor stats</div>')
        online = sum(1 for a in w.agents.values() if not a.suspended)
        html(
            '<div class="board">'
            f'<div class="bidrow"><span>Agents online</span><b class="mono">{online}/10</b></div>'
            f'<div class="bidrow"><span>Jobs in flight</span><b class="mono">{len(w.active)}</b></div>'
            f'<div class="bidrow"><span>Jobs settled</span><b class="mono">{w.n_success}</b></div>'
            f'<div class="bidrow"><span>Disputes & failures</span><b class="mono">{w.n_fail}</b></div>'
            f'<div class="bidrow"><span>Collusion rings flagged</span><b class="mono">{1 if w.ring_detected else 0}</b></div>'
            f'<div class="bidrow"><span>Correlated co-bids (fp_x9)</span><b class="mono">{w.co_bids}</b></div>'
            '</div>')


def _job_options(w: World) -> list[str]:
    return [f"{j.id} · {j.title}" for j in w.active + w.history]


def _target_job(w: World) -> Optional[Job]:
    allj = w.active + w.history
    if st.session_state.get("follow_live", True):
        live = sorted(w.active, key=lambda j: (not j.flagship, j.created))
        return live[0] if live else (w.history[0] if w.history else None)
    opts = _job_options(w)
    if "job_pick" in st.session_state and st.session_state.job_pick not in opts:
        del st.session_state["job_pick"]
    pick = st.session_state.get("job_pick", opts[0] if opts else None)
    for j in allj:
        if f"{j.id} · {j.title}" == pick:
            return j
    return allj[0] if allj else None


def evidence_panel(w: World, job: Job, kind: str) -> None:
    html(f'<div class="sec">Evidence drawer — {job.id} · {kind}</div>')
    if st.button("✕ Close evidence", key="ev_close"):
        st.session_state.ev_kind = None
    if kind == "bids":
        if not job.bids:
            st.info("Bids arrive in the first auction round.")
            return
        cfg = st.session_state.cfg
        cap = min(job.budget, cfg.budget_cap)
        rows = []
        for b in sorted(job.bids.values(), key=lambda b: -w._value(w.agents[b.agent_id], b.ask)):
            a = w.agents[b.agent_id]
            status = ("over budget" if b.ask > cap else
                      ("flagged ×0.30" if a.flagged else ("watch ×0.65" if a.watch else "qualified")))
            rows.append({"Agent": f"{a.emoji} {a.name}", "Ask": b.ask, "Skill μ": round(a.mu, 3),
                         "Value score": round(w._value(a, b.ask), 1),
                         "Status": ("🚩 dump · " if b.dump else "") + status,
                         "Signature": b.sig})
        df = pd.DataFrame(rows)
        df_show(df, height=230)
        st.caption(f"Mechanism: {cfg.mechanism} · lowest price ≠ best value — value = μ^1.4 / ask, "
                   "penalised for fraud flags. All asks are signed JSON messages.")
    elif kind == "artifact":
        if job.cls == "csv" and job.dirty is not None:
            c1, c2 = st.columns(2)
            with c1:
                st.caption(f"📥 Delivered input · {len(job.dirty)} rows (messy source)")
                df_show(job.dirty, height=230)
            with c2:
                st.caption(f"📤 Provider output · {len(job.clean)} rows · checksum {job.artifact['checksum']}")
                df_show(job.clean, height=230)
        elif job.artifact:
            st.json(job.artifact)
        else:
            st.info("Artifact not produced yet.")
    elif kind == "tests":
        if not job.tests:
            st.info("Acceptance tests run after delivery.")
            return
        df = pd.DataFrame([{"Acceptance test": t["test"], "Expectation": t["expect"],
                            "Observed": t["observed"], "Result": "✅ pass" if t["pass"] else "❌ fail"}
                           for t in job.tests])
        df_show(df)
        html(f'<div style="margin-top:6px">score <b class="mono">{job.score:.2f}</b> · '
             f'verifier confidence <b class="mono">{job.conf:.2f}</b> · '
             f'strictness gate <b class="mono">{st.session_state.cfg.strictness:.2f}</b></div>')
    elif kind == "ledger":
        rows = [e for e in w.ledger if e["job"] == job.id]
        if rows:
            df_show(pd.DataFrame(rows)[["id", "kind", "subject", "amount", "hash"]], height=200)
            st.caption("Every entry is anchored into the append-only, hash-chained audit log.")
        else:
            st.info("No ledger entries for this job yet.")
    elif kind == "reputation" and job.winner:
        a = w.agents[job.winner]
        before = job.rep_before or (a.alpha, a.beta)
        m0 = before[0] / sum(before)
        html(
            '<div class="board">'
            f'<div class="ti">{a.emoji} {a.name} — Bayesian skill update</div>'
            f'<div class="meta mono">Beta(α={before[0]:.2f}, β={before[1]:.2f}) → '
            f'Beta(α={a.alpha:.2f}, β={a.beta:.2f})</div>'
            f'<div>{stars_html(m0)} <span class="mono">{m0:.3f}</span> → '
            f'{stars_html(a.mu)} <span class="mono" style="color:{EMERALD}">{a.mu:.3f}</span></div>'
            '<div class="meta">Outcome-weighted: α += test score, β += failure mass. '
            'Fabricated reviews get washed out by verified outcomes.</div></div>')
    elif kind == "audit":
        html(
            '<div class="board"><div class="ti">🕵️ Sybil & collusion evidence</div>'
            f'<div class="meta mono">Mirage Labs fp_x9 ≡ Echo Data Co. fp_x9 · '
            f'{w.co_bids} correlated co-bids · below-cost dump asks</div>'
            '<div class="meta">Graph anomaly detection over shared device fingerprints and '
            'bid-timing correlation. Penalty gates route to the human approval queue.</div></div>')
        html(collusion_svg(w))
    else:
        st.info("Evidence attached when this stage completes.")


def view_run(w: World, cfg: Cfg) -> None:
    st.session_state.setdefault("follow_live", True)
    opts = _job_options(w)
    if not opts:
        html('<div class="empty"><div class="big">🔁</div>No runs yet — the first job posts within seconds.</div>')
        return
    c1, c2 = st.columns([1, 2.4])
    with c1:
        st.checkbox("Follow live job", key="follow_live")
    with c2:
        if "job_pick" in st.session_state and st.session_state.job_pick not in opts:
            del st.session_state["job_pick"]
        st.selectbox("Inspect job", opts, key="job_pick",
                     disabled=st.session_state.follow_live, label_visibility="collapsed")
    job = _target_job(w)
    if job is None:
        html('<div class="empty"><div class="big">🔁</div>No runs yet.</div>')
        return
    outcome_chip = {"settled": chip("SETTLED ✓", EMERALD), "disputed": chip("DISPUTED ✗", RED),
                    "failed": chip("FAILED", RED)}.get(job.outcome, chip(PHASE_LABEL.get(job.phase, job.phase), GOLD))
    html(
        f'<div class="sec">{job.emoji} {job.title} {"🎬" if job.flagship else ""}</div>'
        f'<div class="hud"><span class="hudchip"><b>{job.id}</b></span>'
        f'<span class="hudchip">requester <b>{job.requester}</b></span>'
        f'<span class="hudchip">budget <b>{money(min(job.budget, cfg.budget_cap))}</b></span>'
        f'<span class="hudchip">reference <b>{money(job.ref_price)}</b></span>'
        + (f'<span class="hudchip">settle <b>{money(job.settle)}</b></span>' if job.settle else "")
        + f'<span class="hudchip">{outcome_chip}</span></div>')
    html(pipeline_html(job))
    if job.phase in ("await_release", "await_penalty") and job.approval:
        html(f'<div class="banner">⏳ {job.approval.id} parked here — decide in the '
             f'<b>Approvals</b> tab. The rest of the market keeps trading.</div>')
    html('<div class="sec">Step timeline — typed messages · gates · confidence</div>')
    l, r = st.columns([1.7, 1])
    with l:
        rows = []
        for i, s in enumerate(job.steps):
            c = KIND_COLOR.get(s.kind, GOLD)
            gate = ""
            if s.gate:
                gc = {"auto": EMERALD, "pending": AMBER, "approved": EMERALD,
                      "rejected": RED, "human": AZURE}.get(s.gate, DIM)
                gate = chip(f"gate: {s.gate}", gc)
            conf = (f'<div class="confbar"><div style="width:{int((s.conf or 0) * 100)}%"></div></div>'
                    if s.conf is not None else "")
            rows.append(
                f'<div class="tlr" style="--c:{c}">'
                f'<div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap">'
                f'<div class="ti">{ACTOR_ICON.get(s.actor, "•")} {s.title}</div>'
                f'<span class="mono" style="font-size:10px;color:var(--faint)">T+{s.tick * TICK_SECONDS:.1f}s</span></div>'
                f'<div class="de">{s.detail}</div>'
                f'<div style="margin-top:4px">{chip(s.actor, c)}{gate}</div>{conf}</div>')
        html('<div class="tl">' + "".join(rows) + '</div>')
    with r:
        html('<div class="sec" style="margin-top:0">Open evidence</div>')
        seen: set[str] = set()
        for i, s in enumerate(job.steps):
            if s.evidence and s.evidence not in seen:
                seen.add(s.evidence)
                label = {"bids": "📨 Signed bids & value scores", "artifact": "📦 Artifact (real CSV)",
                         "tests": "🧪 Acceptance-test results", "ledger": "🏦 Escrow entries",
                         "reputation": "🏆 Bayesian update", "audit": "🕵️ Collusion evidence"}[s.evidence]
                if st.button(label, key=f"ev_{job.id}_{s.evidence}"):
                    st.session_state.ev_kind = s.evidence
                    st.session_state.ev_job = job.id
        if st.session_state.get("ev_kind") and st.session_state.get("ev_job") == job.id:
            evidence_panel(w, job, st.session_state.ev_kind)
        else:
            st.caption("Click an evidence item — the drawer persists while the market keeps moving.")


def view_ledger(w: World, cfg: Cfg) -> None:
    html(
        '<div class="hud">'
        + f'<span class="hudchip">held <b style="color:{GOLD2}">{money(w.held())}</b></span>'
        + f'<span class="hudchip">released <b style="color:{EMERALD}">{money0(w.released_sum)}</b></span>'
        + f'<span class="hudchip">fees <b>{money(w.fees_sum)}</b></span>'
        + f'<span class="hudchip">refunds <b style="color:{ROSE}">{money0(w.refunded_sum)}</b></span>'
        + f'<span class="hudchip">insurance <b style="color:{MAGENTA}">{money(w.penalty_sum)}</b></span></div>')
    c1, c2 = st.columns([1.4, 1])
    with c1:
        html('<div class="sec">Cumulative escrow flow</div>')
        if w.ledger:
            df = pd.DataFrame(w.ledger)
            flow = pd.DataFrame({
                "Released": df["amount"].where(df["kind"] == "release", 0.0).cumsum(),
                "Refunded": df["amount"].where(df["kind"] == "refund", 0.0).cumsum(),
                "Fees": df["amount"].where(df["kind"] == "fee", 0.0).cumsum(),
                "Penalties": df["amount"].where(df["kind"] == "penalty", 0.0).cumsum(),
            }).tail(160)
            st.line_chart(flow, height=230, color=[EMERALD, ROSE, GOLD, MAGENTA])
    with c2:
        html('<div class="sec">Funds locked in vault</div>')
        if w.series["held"]:
            st.area_chart(pd.DataFrame({"Held ($)": w.series["held"]}), height=230, color=[GOLD])
    html('<div class="sec">Ledger entries — append-only · event-sourced</div>')
    f1, f2, f3 = st.columns([2, 2, 1])
    kinds_all = ["hold", "release", "fee", "refund", "penalty"]
    with f1:
        st.multiselect("Filter by type", kinds_all, default=kinds_all, key="led_kinds",
                       label_visibility="collapsed")
    with f2:
        st.text_input("Search subject / job id", key="led_q", placeholder="🔎 search subject or job id…",
                      label_visibility="collapsed")
    with f3:
        st.selectbox("Sort", ["Newest first", "Largest amount"], key="led_sort",
                     label_visibility="collapsed")
    rows = [e for e in w.ledger if e["kind"] in st.session_state.led_kinds]
    q = st.session_state.led_q.strip().lower()
    if q:
        rows = [e for e in rows if q in e["subject"].lower() or q in e["job"].lower()]
    rows = list(reversed(rows))
    if st.session_state.led_sort == "Largest amount":
        rows.sort(key=lambda e: -e["amount"])
    if rows:
        df_show(pd.DataFrame(rows[:200])[["id", "kind", "subject", "amount", "job", "hash"]], height=300)
    else:
        html('<div class="empty"><div class="big">🏦</div>No entries match this filter.</div>')
    v1, v2 = st.columns([1, 2.4])
    with v1:
        if st.button("⛓ Verify hash chain", key="chain_btn"):
            n, b = w.verify_chain()
            st.session_state.chain_report = (n, b, w.tick_no)
            st.toast(f"Chain verified: {n} events, {b} breaks.", icon="✅" if b == 0 else "🚨")
    with v2:
        rep = st.session_state.get("chain_report")
        if rep:
            n, b, t = rep
            html(chip(f"✓ {n} events · {b} breaks · verified at T+{t * TICK_SECONDS:.0f}s", EMERALD if b == 0 else RED))
        else:
            st.caption("Recomputes every prev→hash link from genesis (0×64).")


def view_trust(w: World) -> None:
    html('<div class="sec">Reputation leaderboard — Beta posteriors from audited outcomes</div>')
    rows = []
    for a in sorted(w.agents.values(), key=lambda a: -a.mu):
        m, lo, hi = beta_mean_ci(a.alpha, a.beta)
        rows.append({"Agent": f"{a.emoji} {a.name}", "Skill μ": m,
                     "95% CI": f"{lo:.2f}–{hi:.2f}", "Jobs": a.jobs, "Wins": a.wins,
                     "Stake": a.stake,
                     "Status": ("⛔ suspended" if a.suspended else "🚩 flagged" if a.flagged
                                else "👁 watch" if a.watch else "✓ verified")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, height=340,
                 column_config={"Skill μ": st.column_config.ProgressColumn("Skill μ", min_value=0, max_value=1, format="%.3f"),
                                "Stake": st.column_config.NumberColumn("Stake", format="$%.0f")},
                 **wide(st.dataframe, {}))
    c1, c2 = st.columns([1, 1.4])
    with c1:
        html('<div class="sec">Agent profile</div>')
        names = [a.name for a in w.agents.values()]
        st.selectbox("Profile", names, key="prof_pick", label_visibility="collapsed")
        a = next(x for x in w.agents.values() if x.name == st.session_state.prof_pick)
        m, lo, hi = beta_mean_ci(a.alpha, a.beta)
        html(
            f'<div class="stall" style="--ac:{a.color}"><div class="awning"></div><div class="body">'
            f'<div class="nm">{a.emoji} {a.name}</div><div class="tg">{a.tagline}</div>'
            f'<div>{"".join(chip(c, a.color) for c in a.caps)}</div>'
            f'<div style="margin-top:8px">{stars_html(m)} <span class="mono">{m:.3f} [{lo:.2f},{hi:.2f}]</span></div>'
            f'<div class="statrow"><span class="mono">Beta(α={a.alpha:.1f}, β={a.beta:.1f})</span>'
            f'<span class="mono">{a.fingerprint}</span></div>'
            f'<div class="statrow"><span>stake {money(a.stake)} · penalties {a.penalties}</span>'
            f'<span>{a.protocol} · MCP adapter</span></div></div></div>')
        st.caption("Hidden ground truth is used only by the simulator — the market sees verified outcomes only.")
    with c2:
        html('<div class="sec">Posterior densities — top 5 stalls</div>')
        xs = [float(x) for x in np.linspace(0.001, 0.999, 90)]
        top = sorted(w.agents.values(), key=lambda a: -a.mu)[:5]
        df = pd.DataFrame({a.name: beta_pdf(a.alpha, a.beta, xs) for a in top}, index=xs)
        st.line_chart(df, height=252, color=[a.color for a in top])
        st.caption("Density clipped at 10 for display. Mirage & Echo start with fabricated α=8, β=1 — watch verified outcomes wash it out.")
    c3, c4 = st.columns([1.3, 1])
    with c3:
        html('<div class="sec">Collusion graph — shared fingerprints & bid correlation</div>')
        html(collusion_svg(w))
        html(chip("ring detected ✓" if w.ring_detected else "watching fp_x9 pair…",
                  RED if w.ring_detected else GOLD))
    with c4:
        html('<div class="sec">Fraud & dispute feed</div>')
        html(feed_html(w, kinds={"sybil", "penalty", "dispute", "reject"}, n=10))


def view_approvals(w: World, cfg: Cfg) -> None:
    mode_note = {
        "Autonomous within bounds": "Policy auto-approves every gate and logs it. Switch modes in the sidebar to take the wheel.",
        "Approve to act": f"Releases above {money(cfg.gate_above)} and ALL penalties wait for you. Everything else auto-settles.",
        "Suggest only": "Every release and penalty waits for your decision. The market keeps bidding meanwhile.",
    }[cfg.autonomy]
    html(f'<div class="banner">🛡️ Autonomy: <b>{cfg.autonomy}</b> — {mode_note}</div>')
    pend = w.pending()
    html(f'<div class="sec">Approval queue ({len(pend)})</div>')
    if not pend:
        html('<div class="empty"><div class="big">✅</div>All clear. Verified work is settling automatically.<br>'
             '<span style="font-size:12px">Try <b>Approve to act</b> in the sidebar — the next big release will land here.</span></div>')
    for a in pend:
        icon = "🏦" if a.kind == "release" else "⚖️"
        html(
            '<div class="appr">'
            f'<div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px">'
            f'<div style="font-weight:800">{icon} {a.id} · {a.kind.title()} — {a.subject}</div>'
            f'<span class="mono" style="color:{GOLD2};font-weight:700">{money(a.amount)}</span></div>'
            f'<div style="font-size:12.5px;color:var(--dim);margin:5px 0">{a.note}</div>'
            f'<div style="font-size:11px;color:var(--faint)" class="mono">'
            f'created T+{a.created * TICK_SECONDS:.1f}s'
            + (f' · job {a.job_id}' if a.job_id else '') + '</div></div>')
        b1, b2, _ = st.columns([1, 1, 2.2])
        with b1:
            if st.button(f"✅ Approve {a.id}", key=f"ap_{a.id}", type="primary"):
                w.resolve(a.id, "approved")
                st.toast(f"{a.id} approved — {'escrow releases' if a.kind == 'release' else 'stake slashed'} next tick.", icon="✅")
        with b2:
            if st.button(f"✖ Reject {a.id}", key=f"rj_{a.id}"):
                w.resolve(a.id, "rejected")
                st.toast(f"{a.id} rejected — {'requester refunded' if a.kind == 'release' else 'no penalty applied'}.", icon="✖")
    html('<div class="sec">Decision history — human + policy, fully logged</div>')
    if w.approvals_log:
        df = pd.DataFrame([{"id": a.id, "kind": a.kind, "subject": a.subject,
                            "amount": a.amount, "decision": a.decision, "actor": a.actor,
                            "t (s)": round(a.created * TICK_SECONDS, 1)}
                           for a in reversed(w.approvals_log[-60:])])
        df_show(df, height=280)
    else:
        st.caption("No decisions recorded yet.")


def view_evals(w: World, cfg: Cfg) -> None:
    html('<div class="sec">KPI trends — live market convergence</div>')
    if w.series["sr"]:
        df = pd.DataFrame({"Task success": w.series["sr"], "Price efficiency": w.series["pe"],
                           "Fraud detection": w.series["fd"]})
        st.line_chart(df, height=240, color=[EMERALD, GOLD, MAGENTA])
        st.caption("Reliable agents win more jobs; fabricated reputations decay — the market converges.")
    c1, c2 = st.columns(2)
    with c1:
        html('<div class="sec">Baselines — mean ± 95% CI · 3 seeds × 60 cases</div>')
        systems = list(w.baselines.keys())
        metrics = ["Task success", "Price efficiency", "Fraud detection"]
        df = pd.DataFrame({s: [w.baselines[s][m][0] for m in metrics] for s in systems}, index=metrics)
        st.bar_chart(df, height=240, color=[FAINT, AZURE, GOLD])
        rows = []
        for s in systems:
            for m in metrics + ["Time to match (s)"]:
                mu, ci = w.baselines[s][m]
                rows.append({"System": s, "Metric": m, "Mean": mu, "±95% CI": ci})
        df_show(pd.DataFrame(rows), height=210)
    with c2:
        html('<div class="sec">Failure taxonomy — seeded + live</div>')
        tax = pd.DataFrame({"count": pd.Series(w.taxonomy, dtype=int)})
        st.bar_chart(tax, height=240, color=[RED], horizontal=True)
        html('<div class="sec">System card</div>')
        with st.expander("📄 Model & system card — governance summary"):
            st.markdown(
                "- **Synthetic economy** — simulated agents, simulated token ledger; no real funds, no PII.\n"
                "- **Human oversight** — irreversible actions (penalties, large releases) route through approval gates.\n"
                "- **Explainability** — every decision emits a hash-chained audit event; runs are replayable from seed.\n"
                "- **Prompt-injection posture** — retrieved content is data, never instructions; tools run via a policy proxy with idempotency keys.\n"
                "- **Evaluation** — Wilson 95% CIs, ≥3 seeds, frozen holdout; failure taxonomy tracked continuously.\n"
                "- **Disclosure** — the console clearly labels autonomous actions (`policy:auto`) vs human decisions.")
    html('<div class="sec">Export — reproducible bundles</div>')
    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button("⬇ Run bundle (JSON)", json.dumps(w.export(), default=str),
                           file_name=f"agentbazaar_bundle_seed{w.seed}.json", mime="application/json",
                           key="dl_bundle", **wide(st.download_button, {}))
    with e2:
        led_csv = pd.DataFrame(w.ledger).to_csv(index=False) if w.ledger else "id,kind\n"
        st.download_button("⬇ Escrow ledger (CSV)", led_csv, file_name="agentbazaar_ledger.csv",
                           mime="text/csv", key="dl_ledger", **wide(st.download_button, {}))
    with e3:
        rows = [{"system": s, "metric": m, "mean": w.baselines[s][m][0], "ci95": w.baselines[s][m][1]}
                for s in w.baselines for m in w.baselines[s]]
        st.download_button("⬇ Evaluation report (CSV)", pd.DataFrame(rows).to_csv(index=False),
                           file_name="agentbazaar_evals.csv", mime="text/csv",
                           key="dl_evals", **wide(st.download_button, {}))


# --------------------------------------------------------------------------- #
# Live dashboard fragment — one heartbeat drives the whole simulation.
# --------------------------------------------------------------------------- #

NAV = ["🏮 Bazaar Floor", "🔁 Live Run", "🏦 Escrow Ledger",
       "🏆 Reputation & Trust", "✅ Approvals", "📊 Evals & KPIs"]


@st.fragment(run_every=0.7)
def dashboard() -> None:
    """Heartbeat: advance world ticks, then render HUD + KPIs + active view."""
    w: World = st.session_state.world
    cfg: Cfg = st.session_state.cfg
    now = time.monotonic()
    last = st.session_state.get("_hb_last", now)
    st.session_state["_hb_last"] = now
    if st.session_state.get("ctl_running", True):
        acc = st.session_state.get("_acc", 0.0) + min(now - last, 2.0) * cfg.speed
        n = min(int(acc), 5)
        st.session_state["_acc"] = acc - n
        if n:
            try:
                for _ in range(n):
                    w.tick(cfg)
            except Exception as exc:  # safety net: pause visibly, never hard-crash
                st.session_state.ctl_running = False
                st.session_state.last_error = f"{type(exc).__name__}: {exc}"
                st.toast("Simulation paused safely — details in the sidebar.", icon="🛡️")
    if not st.session_state.get("_welcomed", False):
        st.session_state["_welcomed"] = True
        st.toast("Live market running — flagship CSV job in flight. Everything is interactive.", icon="🏮")
    if not w.flagship_celebrated:
        done = next((j for j in w.history if j.flagship and j.outcome == "settled"), None)
        if done:
            w.flagship_celebrated = True
            st.balloons()
            st.toast("Flagship complete: escrow released · reputation updated · cheater penalised 🎉", icon="🎬")
    running = st.session_state.get("ctl_running", True)
    pend = len(w.pending())
    hcol, bcol = st.columns([5, 1])
    with hcol:
        pill = ('<span class="hudchip live"><span class="dot"></span><b>LIVE</b></span>' if running
                else '<span class="hudchip paused"><span class="dot"></span><b>PAUSED</b></span>')
        html(
            '<div class="hud">' + pill
            + f'<span class="hudchip">🕘 <b>{market_clock(w.tick_no)}</b> market time</span>'
            + f'<span class="hudchip">tick <b>{w.tick_no}</b></span>'
            + f'<span class="hudchip">jobs live <b>{len(w.active)}</b></span>'
            + f'<span class="hudchip">escrow held <b style="color:{GOLD2}">{money(w.held())}</b></span>'
            + (f'<span class="hudchip" style="color:{AMBER};border-color:{AMBER}66">⏳ <b>{pend}</b> awaiting approval</span>' if pend else "")
            + f'<span class="hudchip">seed <b>{w.seed}</b></span></div>')
    with bcol:
        if st.button("⏸ Pause" if running else "▶ Resume", key="hud_pause"):
            st.session_state.ctl_running = not running
            st.rerun(scope="app")
    html(kpi_row(w))
    st.session_state.setdefault("nav", NAV[0])
    if st.session_state.nav not in NAV:
        st.session_state.nav = NAV[0]
    st.radio("View", NAV, key="nav", horizontal=True, label_visibility="collapsed")
    view = st.session_state.nav
    if view == NAV[0]:
        view_floor(w, cfg)
    elif view == NAV[1]:
        view_run(w, cfg)
    elif view == NAV[2]:
        view_ledger(w, cfg)
    elif view == NAV[3]:
        view_trust(w)
    elif view == NAV[4]:
        view_approvals(w, cfg)
    else:
        view_evals(w, cfg)
    html('<div class="footer">AgentBazaar v0.1.1 · fully synthetic economy · simulated funds · '
         'deterministic seeded core · hash-chained audit · no API keys · '
         'outcome-verified reputation + escrow, not a static directory.</div>')


# --------------------------------------------------------------------------- #
# Sidebar controls, boot, main
# --------------------------------------------------------------------------- #

CONTROL_DEFAULTS: dict[str, Any] = {
    "ctl_running": True, "ctl_speed": 1.2,
    "ctl_autonomy": "Autonomous within bounds", "ctl_budget": 60, "ctl_gate": 35,
    "ctl_take": 5, "ctl_strict": 0.85, "ctl_rounds": 2, "ctl_bidders": 5,
    "ctl_fraud": 35, "ctl_dynamic": True, "ctl_mech": "Second-price (VCG-style)",
    "ctl_seed": 42137,
}


def _init_state() -> None:
    for k, v in CONTROL_DEFAULTS.items():
        st.session_state.setdefault(k, v)
    if "world" not in st.session_state:
        w = build_world(int(st.session_state.ctl_seed))
        st.session_state.world = w
        st.session_state.checks = self_check(w)
    st.session_state.setdefault("_hb_last", time.monotonic())
    st.session_state.setdefault("_acc", 0.0)


def _rebuild(seed: int) -> None:
    w = build_world(seed)
    st.session_state.world = w
    st.session_state.checks = self_check(w)
    for k in ("ev_kind", "ev_job", "job_pick", "chain_report", "_welcomed", "_acc", "last_error"):
        st.session_state.pop(k, None)
    st.session_state.follow_live = True
    st.session_state["_hb_last"] = time.monotonic()


def _launch_flagship() -> None:
    w: World = st.session_state.world
    if any(j.flagship for j in w.active):
        st.toast("Flagship already in flight — watch the Live Run tab.", icon="🎬")
        return
    w.spawn(st.session_state.cfg, flagship=True)
    w.flagship_celebrated = False
    st.session_state.ctl_running = True
    st.session_state.nav = "🔁 Live Run"
    st.session_state.follow_live = True
    st.toast("Flagship posted: CSV job → 5 bids → best value → verify → escrow → penalty.", icon="🎬")


def _sidebar() -> None:
    with st.sidebar:
        html('<div style="font-weight:800;font-size:20px;margin-bottom:2px">🏮 <span style="color:'
             + GOLD2 + '">AgentBazaar</span> Console</div>'
             '<div style="font-size:11px;color:var(--dim);margin-bottom:10px">'
             'Every control applies live, mid-run.</div>')
        if st.session_state.get("last_error"):
            html(chip("🛡️ paused safely: " + st.session_state.last_error, RED))
        st.toggle("▶ Simulation running", key="ctl_running")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("⏭ Step once", key="sb_step"):
                st.session_state.world.tick(st.session_state.cfg)
        with c2:
            if st.button("🎬 Flagship", key="sb_flag", type="primary"):
                _launch_flagship()
                st.rerun()
        st.slider("Speed (ticks / sec)", 0.5, 3.0, step=0.25, key="ctl_speed")
        html('<div class="sec" style="margin:14px 0 6px">Mechanism & trust</div>')
        st.selectbox("Autonomy level", ["Autonomous within bounds", "Approve to act", "Suggest only"],
                     key="ctl_autonomy")
        st.selectbox("Auction mechanism", ["Second-price (VCG-style)", "Best-value (first price)"],
                     key="ctl_mech")
        st.slider("Auction rounds", 1, 3, key="ctl_rounds")
        st.slider("Bidders per auction", 3, 8, key="ctl_bidders")
        st.slider("Verification strictness", 0.50, 1.00, step=0.05, key="ctl_strict")
        st.slider("Fraud pressure (%)", 0, 100, key="ctl_fraud")
        html('<div class="sec" style="margin:14px 0 6px">Escrow & budget</div>')
        st.slider("Budget cap ($ / job) — live constraint", 20, 120, key="ctl_budget")
        st.slider("Human gate above ($)", 0, 100, key="ctl_gate")
        st.slider("Platform take rate (%)", 3, 8, key="ctl_take")
        st.toggle("Dynamic pricing", key="ctl_dynamic")
        html('<div class="sec" style="margin:14px 0 6px">Reproducibility</div>')
        st.number_input("World seed", 1, 999999, key="ctl_seed")
        r1, r2 = st.columns(2)
        with r1:
            if st.button("↺ Reset world", key="sb_reset"):
                _rebuild(int(st.session_state.ctl_seed))
                st.rerun()
        with r2:
            if st.button("🎲 Randomize", key="sb_rand"):
                ns = random.randint(1, 999999)
                st.session_state.ctl_seed = ns
                _rebuild(ns)
                st.rerun()
        with st.expander("📐 Architecture & run notes"):
            st.markdown(
                "**Pipeline:** Requester → Broker → Providers → Acceptance verifier → "
                "Escrow ledger → Reputation engine. Typed messages, event-sourced, hash-chained.\n\n"
                "**Trust:** Beta posteriors updated only by audited outcomes; Sybil detection via "
                "shared fingerprints + bid correlation; second-price procurement discipline.\n\n"
                "**Windows / VS Code:** `pip install -r requirements.txt` then `streamlit run app.py`. "
                "Offline, CPU-only, no API keys.\n\n"
                "**Safety:** human approval gates, policy-checked tool proxy, PII-free synthetic data, "
                "replayable seeded runs.")
        st.caption(f"deterministic core ✓ {st.session_state.get('checks', 0)}/8 invariants · "
                   f"seed {st.session_state.world.seed}")
    st.session_state.cfg = Cfg(
        speed=float(st.session_state.ctl_speed),
        autonomy=st.session_state.ctl_autonomy,
        budget_cap=float(st.session_state.ctl_budget),
        gate_above=float(st.session_state.ctl_gate),
        take_rate=float(st.session_state.ctl_take),
        strictness=float(st.session_state.ctl_strict),
        rounds=int(st.session_state.ctl_rounds),
        n_bidders=int(st.session_state.ctl_bidders),
        fraud_pressure=float(st.session_state.ctl_fraud) / 100,
        dynamic=bool(st.session_state.ctl_dynamic),
        mechanism=st.session_state.ctl_mech,
    )


def _theme() -> None:
    """Best-effort native theming; CSS above is the guaranteed layer."""
    for k, v in {
        "theme.primaryColor": GOLD, "theme.backgroundColor": "#0E0B16",
        "theme.secondaryBackgroundColor": "#1E1830", "theme.textColor": INK,
    }.items():
        try:
            st.set_option(k, v)
        except Exception:
            pass


def main() -> None:
    """Entry point."""
    st.set_page_config(page_title="AgentBazaar — Agent-to-Agent Trust Marketplace",
                       page_icon="🏮", layout="wide", initial_sidebar_state="expanded")
    _theme()
    html(CSS)
    _init_state()
    _sidebar()
    html('<div class="topbar"><span style="font-size:30px">🏮</span>'
         '<span class="logo">AgentBazaar</span>'
         '<span class="tagline">Outcome-verified reputation · escrow-settled agent commerce · '
         'reverse auctions over capability cards</span></div>')
    dashboard()


if __name__ == "__main__":
    main()