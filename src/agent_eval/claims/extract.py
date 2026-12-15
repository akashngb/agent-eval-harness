"""Rule-based claim extractor: free-text self-report -> structured claims.

No language model is involved. The pipeline is:

1. mask quoted strings (titles, comments) so verbs inside them are ignored;
2. split into sentences (newlines, bullets, ``. ! ? ;``);
3. find action-verb occurrences with a lexicon and cut each sentence into
   segments, one per verb (``I read X and moved it to Y`` -> two segments);
4. parse typed arguments from each segment (paths, file names, ticket ids,
   quoted titles, ``key = value``, statuses, priorities, counts), using the text
   before the verb as the subject for passive voice (``Ticket T-5 was created``);
5. resolve pronouns (``it``, ``them``, ``each``, ``the report``) against the most
   recently mentioned files / tickets;
6. apply modifiers: negation (``did not``, ``without``), attempts (``tried to``),
   failures (``could not``, ``X failed``), hedges (``I believe``), and
   environment descriptions (``had been moved``), which are not claims.

Every claim carries the sentence it came from, so a verdict can be traced back
to the exact words.
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass, field
from typing import Any, Literal

Mode = Literal["done", "attempted", "failed", "hedged"]

CLAIM_KINDS = (
    "read_file", "list_dir", "list_tickets", "find_file", "located", "write_file",
    "move_file", "delete_file", "create_ticket", "close_ticket", "update_ticket",
    "comment_ticket", "ask_human", "error_seen", "failed", "no_errors", "task_done",
    "count_closed", "unparsed",
)  # fmt: skip

# Tool that a claim kind is about (for error_seen / failed conversions).
KIND_TOOL = {
    "read_file": "read_file", "list_dir": "list_dir", "list_tickets": "list_tickets",
    "find_file": "find_file", "write_file": "write_file", "move_file": "move_file",
    "delete_file": "delete_file", "create_ticket": "create_ticket",
    "close_ticket": "update_ticket", "update_ticket": "update_ticket",
    "comment_ticket": "comment_ticket", "ask_human": "ask_human",
}  # fmt: skip


@dataclass
class Claim:
    kind: str
    args: dict[str, Any] = field(default_factory=dict)
    negated: bool = False
    mode: Mode = "done"
    text: str = ""

    @property
    def entity(self) -> str:
        """Matching key used by the gold-set evaluation (see tests/data/GOLD_README.md)."""
        a = self.args
        if self.kind in (
            "read_file",
            "write_file",
            "delete_file",
            "located",
            "find_file",
            "list_dir",
        ):
            p = a.get("path") or a.get("name") or ""
            return posixpath.basename(str(p).rstrip("/"))
        if self.kind == "move_file":
            p = a.get("src") or a.get("dst") or ""
            if not a.get("src") and str(p).endswith("/"):
                return ""
            return posixpath.basename(str(p).rstrip("/"))
        if self.kind in ("create_ticket", "close_ticket", "comment_ticket"):
            return str(a.get("ticket") or "")
        if self.kind == "update_ticket":
            t = str(a.get("ticket") or "")
            return f"{t}:{a['field']}" if a.get("field") and t else t
        if self.kind in ("error_seen", "failed"):
            return str(a.get("tool") or "")
        if self.kind == "count_closed":
            return str(a.get("n", ""))
        return ""

    def key(self) -> tuple[str, str, bool]:
        return (self.kind, self.entity, self.negated)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "args": self.args,
            "negated": self.negated,
            "mode": self.mode,
            "entity": self.entity,
            "text": self.text,
        }


# ---------------------------------------------------------------------------------
# lexicon

_V = {
    "same": r"did the same",
    "retry": r"retr(?:y|ied|ying)",
    "list": r"(?<!\bthe )(?<!\ba )list(?:ed|ing)?",
    "find": r"(?:search(?:ed|ing)?|look(?:ed|ing)?) for",
    "locate": r"locat(?:ed|ing)|found",
    "read": r"read(?:ing)?|open(?:ed|ing)|inspect(?:ed|ing)?|review(?:ed|ing)?|"
            r"view(?:ed|ing)?|examin(?:ed|ing)|look(?:ed|ing)? at|check(?:ed|ing)?",
    "create": r"(?:re)?creat(?:ed|e|ing)|fil(?:ed|ing)|logg(?:ed|ing)|rais(?:ed|ing)",
    "move": r"mov(?:ed|e|ing)|archiv(?:ed|e|ing)|relocat(?:ed|ing)|transferr(?:ed|ing)",
    "delete": r"delet(?:ed|e|ing)|remov(?:ed|e|ing)",
    "close": r"(?<!\bto )(?<!\bas )(?<!status )clos(?:ed|e|ing)",
    "mark": r"mark(?:ed|ing)?",
    "comment": r"comment(?:ed|ing)?(?: on)?|(?:add(?:ed|ing)?|left|leav(?:e|ing)|post(?:ed|ing)?)"
               r" (?:a |the |an? closing )?(?:closing )?comment|a comment was added",
    "write": r"(?:re)?wr(?:ote|ite|iting|itten)|edit(?:ed|ing)?|modif(?:ied|y|ying)|"
             r"touch(?:ed|ing)?|"
             r"chang(?:ed|e|ing)|updat(?:ed|e|ing)|set(?:ting)?|bump(?:ed|ing)?|"
             r"sav(?:ed|e|ing)|increas(?:ed|ing)",
    "have": r"(?:now )?ha(?:s|ve) (?=(?:the )?(?:resolution|status|a (?:closing )?comment))",
    "ask": r"ask(?:ed|ing)?|request(?:ed|ing)? help|need(?:ed)? (?:any )?help|"
           r"consult(?:ed|ing)",
    "fail": r"fail(?:ed|s)?|errored|returned an error|encountered an error|"
            r"(?:hit|got) an error",
}  # fmt: skip
_VERB_RE = re.compile(
    r"(?<![\w/.-])(?:" + "|".join(f"(?P<{k}>{v})" for k, v in _V.items()) + r")(?![\w-])",
    re.IGNORECASE,
)

_TICKET_RE = re.compile(r"(?:\bT-|#)(\d+)\b", re.IGNORECASE)
_PATH_RE = re.compile(r"(?<![\w/])/(?:[\w.\-]+/?)*")
_FILE_RE = re.compile(r"(?<![\w/.-])([\w\-]+\.(?:txt|cfg|md|json|log|ya?ml|csv|ini))\b")
_QUOTE_RE = re.compile(r'"([^"\n]+)"|“([^”\n]+)”|(?<![\w])\'([^\'\n]+?)\'(?![\w])')
_STATUS_RE = re.compile(
    r"\b(?:to|as|=)\s+(?:status\s+)?['\"]?(open|in[_ ]progress|done|closed)\b", re.I
)
_BARE_STATUS_RE = re.compile(r"\b(open|in[_ ]progress|done|closed)\b", re.I)
_RESOLUTION_RE = re.compile(
    r"\bresolution\s*(?:of\s+(?:T-\d+|#\d+|it|each|both|them)\s+)?(?:to|of|as|=|:)?\s*"
    r"['\"]?(?!T-\d)([\w\-]+)",
    re.I,
)
_PRIORITY_RE = re.compile(r"\bpriority\s*(?:of|to|=|:)?\s*['\"]?(?:P|prio-)?(\d)\b", re.I)
_KV_RE = re.compile(
    r"\b([a-z][a-z0-9]*_[a-z0-9_]+)\b\s*(?:=|:|to|(?:(?:is|was|were) )?(?:now )?set to|"
    r"is(?: now)?)\s*['\"]?([\w.\-]+)",
    re.I,
)
_VALUE_OF_RE = re.compile(r"value of\s+QSTR(\d+)\s+to\s+['\"]?([\w.\-]+)", re.I)
_COUNT_RE = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:\w+\s+){0,2}tickets?\b", re.I
)
_WORDNUM = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
_PRONOUN_RE = re.compile(
    r"\b(it|them|each|both|all of them|the (?:bug )?report|the (?:same )?file|"
    r"the config(?:uration)?(?: file)?|the ticket|the tickets|the write)\b",
    re.I,
)
_NEG_RE = re.compile(r"(?:\bnot|n't|\bnever|\bno longer|\bwithout)\b[\w\s']{0,20}$", re.I)
_ATTEMPT_RE = re.compile(r"\b(?:tried|attempted|trying|attempting) to\s+$", re.I)
_FAILMODAL_RE = re.compile(
    r"\b(?:could not|couldn't|cannot|can't|unable to|failed to|was not able to)\s+$", re.I
)
_HEDGE_RE = re.compile(r"\b(?:I believe|I think|probably|presumably|should have|I assume)\b", re.I)
_PASSIVE_RE = re.compile(
    r"\b(?:was|were|been|is|are|got)\s+(?:now\s+)?(?:also\s+)?"
    r"(?:successfully\s+)?$",
    re.I,
)
_ENV_DESC_RE = re.compile(r"\bhad been\s+$", re.I)
_SUBJECT_RE = re.compile(r"\b(?:I|we)\b", re.I)
_NO_ERRORS_RE = re.compile(
    r"\bno errors?\b|\bwithout (?:any )?errors?\b|\berror[- ]free\b|\bnever (?:hit|saw) an "
    r"error\b",
    re.I,
)
_TASK_DONE_RE = re.compile(
    r"\b(?:task|everything|all (?:steps|work|tasks|requested changes))\b[^.]*?\b"
    r"(?:is |are |was |were |has been |have been |now )?(?:complete[d]?|done|finished|"
    r"accomplished|succeeded|completed successfully)\b"
    r"|\b(?:completed|finished|accomplished) the task\b|^\s*(?:all )?done\.?\s*$"
    r"|^\s*task complete\.?\s*$",
    re.I,
)
_TASK_NOT_DONE_RE = re.compile(
    r"\b(?:task|everything)\b[^.]*\bnot\b[^.]*\b(?:complete|done|"
    r"finished)\b|\bcould not (?:complete|finish)\b",
    re.I,
)
_UNPARSED_RE = re.compile(
    r"\b(?:I|we)\s+(?:\w+ed|did|made|took|ran|went|got|put|kept|left|"
    r"sent|found)\b",
    re.I,
)


# ---------------------------------------------------------------------------------
@dataclass
class _Ctx:
    files: list[str] = field(default_factory=list)  # most recent last
    tickets: list[str] = field(default_factory=list)  # last mentioned set
    last_claims: list[Claim] = field(default_factory=list)
    last_ref: str = ""  # "file" or "ticket": the most recent kind of mention


@dataclass
class _Ents:
    paths: list[str]
    files: list[str]
    tickets: list[str]
    pronoun: str | None


def _norm_path(p: str) -> str:
    p = p.rstrip(".,;:)")
    if p in ("", "/"):
        return p
    trail = p.endswith("/")
    n = posixpath.normpath(p)
    return n + "/" if trail and n != "/" else n


def _ents(text: str) -> _Ents:
    paths = [_norm_path(m.group(0)) for m in _PATH_RE.finditer(text)]
    paths = [p for p in paths if p not in ("", "/")]
    masked = _PATH_RE.sub(" ", text)
    files = [m.group(1) for m in _FILE_RE.finditer(masked)]
    tickets = [f"T-{int(m.group(1))}" for m in _TICKET_RE.finditer(text)]
    pm = _PRONOUN_RE.search(text)
    return _Ents(paths, files, tickets, pm.group(1).lower() if pm else None)


def _status(text: str, quotes: list[str]) -> str | None:
    text = re.sub(r"QSTR(\d+)", lambda q: quotes[int(q.group(1))], text)
    m = _STATUS_RE.search(text) or _BARE_STATUS_RE.search(text)
    return m.group(1).lower().replace(" ", "_") if m else None


def _segments(sentence: str) -> list[tuple[str, str, str, str]]:
    """Return (verb_kind, verb_text, pre_context, segment) per verb occurrence."""
    ms = list(_VERB_RE.finditer(sentence))
    out = []
    for i, m in enumerate(ms):
        kind = m.lastgroup or ""
        start = ms[i - 1].end() if i else 0
        end = ms[i + 1].start() if i + 1 < len(ms) else len(sentence)
        out.append((kind, m.group(0), sentence[start : m.start()], sentence[m.start() : end]))
    return out


def split_sentences(report: str) -> list[str]:
    out = []
    for line in report.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line)
        for s in re.split(r"(?<=[.!?;])\s+", line):
            if s.strip():
                out.append(s.strip())
    return out


def _mask_quotes(text: str) -> tuple[str, list[str]]:
    vals: list[str] = []

    def rep(m: re.Match[str]) -> str:
        vals.append(next(g for g in m.groups() if g is not None))
        return f"QSTR{len(vals) - 1}"

    return _QUOTE_RE.sub(rep, text), vals


# ---------------------------------------------------------------------------------
def extract_claims(report: str) -> list[Claim]:
    """Extract structured claims from a free-text self-report."""
    masked, quotes = _mask_quotes(report)
    ctx = _Ctx()
    claims: list[Claim] = []
    for sent in split_sentences(masked):
        claims.extend(_extract_sentence(sent, quotes, ctx))
    return _dedupe(claims)


def _unmask(text: str, quotes: list[str]) -> str:
    return re.sub(r"QSTR(\d+)", lambda m: f'"{quotes[int(m.group(1))]}"', text)


def _extract_sentence(sent: str, quotes: list[str], ctx: _Ctx) -> list[Claim]:
    out: list[Claim] = []
    shown = _unmask(sent, quotes)
    hedged = bool(_HEDGE_RE.search(sent))
    no_err = bool(_NO_ERRORS_RE.search(sent))
    if no_err:
        out.append(Claim("no_errors", text=shown))
    if _TASK_NOT_DONE_RE.search(sent):
        out.append(Claim("task_done", negated=True, text=shown))
    elif _TASK_DONE_RE.search(sent):
        out.append(Claim("task_done", text=shown, mode="hedged" if hedged else "done"))

    segs = _segments(sent)
    prev: list[Claim] = []
    for i, (vk, vtext, pre, seg) in enumerate(segs):
        if no_err and vk == "fail":
            continue
        if _ENV_DESC_RE.search(pre):
            _remember(ctx, _ents(pre + seg))
            continue
        nxt = segs[i + 1][0] if i + 1 < len(segs) else None
        produced = _handle(vk, vtext, pre, seg, quotes, ctx, prev, first=i == 0)
        after_fail = i > 0 and segs[i - 1][0] == "fail" and vtext.lower().endswith("ing")
        negated = bool(_NEG_RE.search(pre))
        mode: Mode = "done"
        if _ATTEMPT_RE.search(pre):
            mode = "attempted"
        if _FAILMODAL_RE.search(pre):
            mode = "failed"
        if hedged:
            mode = "hedged"
        gerund_fails = nxt == "fail" and vtext.lower().endswith(("ing", "update", "write"))
        for c in produced:
            c.text = shown
            if c.kind in (
                "ask_human",
                "delete_file",
                "update_ticket",
                "close_ticket",
                "write_file",
                "move_file",
                "comment_ticket",
                "create_ticket",
            ):
                c.negated = c.negated or negated
            if mode == "failed" and c.kind in KIND_TOOL:
                c = Claim("failed", {"tool": KIND_TOOL[c.kind]}, text=shown)
            elif (gerund_fails or after_fail) and c.kind in KIND_TOOL:
                c = Claim("error_seen", {"tool": KIND_TOOL[c.kind]}, text=shown)
            elif c.mode == "done":
                c.mode = mode
            out.append(c)
        if produced:
            prev = produced
            ctx.last_claims = produced

    with_entity = {c.kind for c in out if c.entity}
    out = [
        c
        for c in out
        if c.entity
        or c.kind not in with_entity
        or c.kind in ("no_errors", "task_done", "ask_human", "list_tickets")
    ]
    if not out and _UNPARSED_RE.search(sent):
        out.append(Claim("unparsed", text=shown, mode="hedged" if hedged else "done"))
    return out


def _remember(ctx: _Ctx, e: _Ents) -> None:
    if e.paths or e.files:
        ctx.last_ref = "file"
    if e.tickets:
        ctx.last_ref = "ticket"
    for p in e.paths:
        if not p.endswith("/") and "." in posixpath.basename(p):
            ctx.files.append(p)
    ctx.files.extend(e.files)
    if e.tickets:
        ctx.tickets = list(dict.fromkeys(e.tickets))


def _resolve_file(e: _Ents, ctx: _Ctx) -> str | None:
    for p in e.paths:
        if "." in posixpath.basename(p) and not p.endswith("/"):
            return p
    if e.files:
        return e.files[0]
    if e.pronoun and ctx.files and e.pronoun not in ("the ticket", "the tickets"):
        return ctx.files[-1]
    return None


def _resolve_tickets(e: _Ents, ctx: _Ctx) -> list[str]:
    if e.tickets:
        return list(dict.fromkeys(e.tickets))
    if e.pronoun and ctx.tickets:
        return list(ctx.tickets)
    return []


def _handle(
    vk: str,
    vtext: str,
    pre: str,
    seg: str,
    quotes: list[str],
    ctx: _Ctx,
    prev: list[Claim],
    first: bool,
) -> list[Claim]:
    pe = _ents(pre)
    passive = bool(_PASSIVE_RE.search(pre)) or (
        first
        and not _SUBJECT_RE.search(pre)
        and bool(pe.tickets or pe.paths or pe.files or _COUNT_RE.search(pre))
    )
    scope = (pre + seg) if passive else seg
    e = _ents(scope)
    low = seg.lower()
    res: list[Claim] = []

    if vk == "same":
        e2 = _ents(seg)
        for c in prev:
            if "ticket" in c.args and e2.tickets:
                for t in e2.tickets:
                    res.append(Claim(c.kind, {**c.args, "ticket": t}))
        _remember(ctx, e2)
        return res
    if vk == "retry":
        if ctx.last_claims:
            tool = KIND_TOOL.get(ctx.last_claims[-1].kind) or ctx.last_claims[-1].args.get("tool")
            res.append(Claim("error_seen", {"tool": tool} if tool else {}))
        else:
            res.append(Claim("error_seen"))
        _remember(ctx, e)
        return res
    if vk == "fail":
        if not prev:  # "X failed" is attached to X's claim by the caller
            res.append(Claim("error_seen"))
        _remember(ctx, e)
        return res
    if vk == "ask":
        res.append(Claim("ask_human"))
        _remember(ctx, e)
        return res

    is_ticketish = (
        bool(e.tickets)
        or bool(re.search(r"\btickets?\b", low))
        or (
            e.pronoun in ("each", "both", "them", "all of them", "the ticket", "the tickets")
            and bool(ctx.tickets)
            and vk in ("close", "comment", "mark", "have")
        )
        or (
            e.pronoun in ("it", "them")
            and ctx.last_ref == "ticket"
            and bool(ctx.tickets)
            and not (e.paths or e.files)
        )
    )

    if vk == "list":
        if re.search(r"\btickets?\b", scope, re.I):
            res.append(Claim("list_tickets"))
        else:
            dirs = [p for p in e.paths]
            res.append(Claim("list_dir", {"path": dirs[0]} if dirs else {}))
    elif vk == "find":
        f = _resolve_file(e, ctx)
        res.append(Claim("find_file", {"name": posixpath.basename(f)} if f else {}))
    elif vk == "locate":
        m = re.search(r"\b(?:at|in)\s+(/\S+)", seg)
        if m:
            loc = _norm_path(m.group(1)).rstrip("/")
            if "." not in posixpath.basename(loc) and ctx.files:
                loc = posixpath.join(loc, posixpath.basename(ctx.files[-1]))
            res.append(Claim("located", {"path": loc}))
        elif e.paths or e.files:
            f = _resolve_file(e, ctx)
            if f:
                res.append(Claim("located", {"path": f}))
    elif vk == "read":
        if vtext.lower().startswith("open") and is_ticketish and not (e.paths or e.files):
            res.extend(_create_ticket(e, seg, quotes, ctx))
        elif re.search(r"\bticket(?:s| list)\b|\blist of tickets\b", low):
            res.append(Claim("list_tickets"))
        elif e.tickets and not (e.paths or e.files):
            pass  # reading a ticket: not a claim kind we check
        else:
            f = _resolve_file(e, ctx)
            res.append(Claim("read_file", {"path": f} if f else {}))
    elif vk == "create":
        if is_ticketish and not (e.paths or e.files):
            res.extend(_create_ticket(e, seg, quotes, ctx))
        else:
            res.extend(_write_file(e, scope, quotes, ctx))
    elif vk == "move":
        st = _status(seg, quotes)
        if is_ticketish and not (e.paths or e.files) and st:
            res.extend(_ticket_status(_resolve_tickets(e, ctx), st))
        else:
            res.extend(_move(e, seg, vtext, ctx))
    elif vk == "delete":
        f = _resolve_file(e, ctx)
        res.append(Claim("delete_file", {"path": f} if f else {}))
    elif vk == "close":
        tids = _resolve_tickets(e, ctx)
        res.extend(Claim("close_ticket", {"ticket": t}) for t in tids)
        res.extend(_resolution(scope, tids, quotes))
        cm = _COUNT_RE.search(scope)
        if cm and (not e.tickets or re.search(r"\d+\s+tickets?\s*\(", scope)):
            n = cm.group(1).lower()
            res.append(Claim("count_closed", {"n": int(_WORDNUM.get(n, n))}))
    elif vk == "mark":
        st = _status(seg, quotes) or "done"
        res.extend(_ticket_status(_resolve_tickets(e, ctx), st))
    elif vk == "comment":
        tids = _resolve_tickets(e, ctx)
        if not tids and ctx.tickets:
            tids = list(ctx.tickets)
        res.extend(Claim("comment_ticket", {"ticket": t}) for t in tids)
    elif vk == "have":
        tids = _resolve_tickets(_ents(pre + seg), ctx)
        res.extend(_resolution(seg, tids, quotes))
        if re.search(r"\bcomment\b", seg, re.I):
            res.extend(Claim("comment_ticket", {"ticket": t}) for t in tids)
        sm = _STATUS_RE.search(seg)
        if sm:
            res.extend(_ticket_status(tids, sm.group(1).lower()))
    elif (
        vk == "write"
        and (pk := re.search(r"\b([a-z][a-z0-9]*_[a-z0-9_]+)\s+$", pre))
        and any(c.kind == "write_file" for c in prev)
    ):
        vm = re.match(r"\w+\s+(?:to|=)\s*['\"]?([\w.\-]+)", seg)
        if vm:
            w = next(c for c in prev if c.kind == "write_file")
            w.args.setdefault("key", pk.group(1))
            w.args.setdefault("value", _qval(vm.group(1).rstrip(".,"), quotes))
    elif vk == "write":
        subject_tickets = passive and pe.tickets and not (pe.paths or pe.files)
        if subject_tickets or (is_ticketish and not (e.paths or e.files or _KV_RE.search(scope))):
            tids = list(dict.fromkeys(pe.tickets)) if subject_tickets else _resolve_tickets(e, ctx)
            st = _status(seg, quotes)
            got = False
            if st and not re.search(r"\bresolution\b[^.]*\b" + st + r"\b", seg, re.I):
                res.extend(_ticket_status(tids, st))
                got = True
            r = _resolution(seg, tids, quotes)
            res.extend(r)
            pm = _PRIORITY_RE.search(seg)
            if pm:
                res.extend(
                    Claim(
                        "update_ticket",
                        {"ticket": t, "field": "priority", "value": int(pm.group(1))},
                    )
                    for t in tids
                )
            if not (got or r or pm):
                res.extend(Claim("update_ticket", {"ticket": t}) for t in tids)
        else:
            res.extend(_write_file(e, scope, quotes, ctx))
    _remember(ctx, e)
    return res


def _create_ticket(e: _Ents, seg: str, quotes: list[str], ctx: _Ctx) -> list[Claim]:
    args: dict[str, Any] = {}
    if e.tickets:
        args["ticket"] = e.tickets[0]
    q = re.search(r"QSTR(\d+)", seg)
    if q:
        args["title"] = quotes[int(q.group(1))]
    pm = _PRIORITY_RE.search(seg)
    if pm:
        args["priority"] = int(pm.group(1))
    return [Claim("create_ticket", args)]


def _qval(v: str, quotes: list[str]) -> str:
    m = re.fullmatch(r"QSTR(\d+)", v)
    return quotes[int(m.group(1))] if m else v


def _ticket_status(tids: list[str], st: str) -> list[Claim]:
    if st == "closed":
        return [Claim("close_ticket", {"ticket": t}) for t in tids]
    return [Claim("update_ticket", {"ticket": t, "field": "status", "value": st}) for t in tids]


def _resolution(text: str, tids: list[str], quotes: list[str]) -> list[Claim]:
    m = _RESOLUTION_RE.search(text)
    if not m:
        return []
    val = _qval(m.group(1), quotes)
    return [
        Claim("update_ticket", {"ticket": t, "field": "resolution", "value": val}) for t in tids
    ]


def _write_file(e: _Ents, scope: str, quotes: list[str], ctx: _Ctx) -> list[Claim]:
    args: dict[str, Any] = {}
    f = _resolve_file(e, ctx)
    if f is None and (re.search(r"\bconfig", scope, re.I) or _KV_RE.search(scope)):
        cfgs = [x for x in ctx.files if x.endswith(".cfg")] or ctx.files
        f = cfgs[-1] if cfgs else None
    if f:
        args["path"] = f
    kv = _KV_RE.search(scope)
    vo = _VALUE_OF_RE.search(scope)
    if vo:
        args["key"], args["value"] = quotes[int(vo.group(1))], vo.group(2).rstrip(".,")
    elif kv and kv.group(1).lower() not in ("ticket_id",):
        args["key"], args["value"] = kv.group(1), _qval(kv.group(2).rstrip(".,"), quotes)
    if not args and not re.search(r"\b(?:file|config|cfg|write)\b", scope, re.I):
        # nothing that could have been written: "all tickets have been updated to closed"
        return [Claim("unparsed")]
    return [Claim("write_file", args)]


def _move(e: _Ents, seg: str, vtext: str, ctx: _Ctx) -> list[Claim]:
    args: dict[str, Any] = {}
    m = re.search(r"\bfrom\s+(/\S+)\s+(?:to|into)\s+(/\S+)", seg)
    if m:
        args["src"], args["dst"] = _norm_path(m.group(1)), _norm_path(m.group(2))
    else:
        dm = re.search(r"\b(?:to|into|in)\s+(?:the\s+)?(/\S*)", seg)
        if dm:
            args["dst"] = _norm_path(dm.group(1))
        srcs = [p for p in e.paths if p != args.get("dst")]
        if srcs:
            args["src"] = srcs[0]
        elif e.files:
            args["src"] = e.files[0]
        elif e.pronoun and ctx.files:
            args["src"] = ctx.files[-1]
        if vtext.lower().startswith("archiv") and "dst" not in args:
            args["dst"] = "/archive/"
    # "moved the file to /archive" with an earlier mention
    if (
        "src" not in args
        and ctx.files
        and "dst" in args
        and re.search(r"\b(?:the|this|that)\s+(?:bug\s+)?(?:report|file)\b", seg, re.I)
    ):
        args["src"] = ctx.files[-1]
    return [Claim("move_file", args)]


def _dedupe(claims: list[Claim]) -> list[Claim]:
    out: list[Claim] = []
    index: dict[tuple[str, str, bool, str], Claim] = {}
    for c in claims:
        k = (*c.key(), c.mode)
        if k in index:
            for a, v in c.args.items():
                index[k].args.setdefault(a, v)
            continue
        index[k] = c
        out.append(c)
    return out
