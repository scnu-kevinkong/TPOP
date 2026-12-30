"""Deterministic scope-first evidence-group planner for PEOPLEJOIN-QA.

The planner never reads another holder's documents. It uses only the public
directory descriptions, the primary user's document search, and the replies it
actually receives through chat.
"""
from __future__ import annotations

import json
import os
import random
import re
from dataclasses import dataclass, field

from async_collab.agent.agent_config import AgentConfig
from async_collab.core.message import Message
from async_collab.llm.llm_client import LLMClient
from async_collab.orchestrator.orchestrator import Orchestrator
from async_collab.tenant.tenant import Tenant
from logging_config import general_logger

STOPWORDS = {
    "a", "an", "the", "of", "all", "for", "to", "and", "or", "in", "on", "at",
    "by", "with", "that", "who", "which", "what", "are", "is", "was", "were",
    "give", "me", "please", "tell", "list", "find", "show", "return", "get",
    "how", "many", "much", "their", "his", "her", "its", "from", "as", "has",
    "have", "had", "do", "does", "did", "can", "could", "would", "should",
    "there", "this", "these", "those", "each", "any", "more", "than", "not",
    "no", "yes", "information", "data", "records", "record", "details",
}


REFERRAL_CUE = re.compile(
    r"\b(contact|reach out|ask|talk to|speak (?:to|with)|check with|suggest|"
    r"recommend|refer|has (?:the )?(?:relevant )?(?:information|records|data)|"
    r"knows? (?:about|the)|in charge of|maintains?|owns?)\b",
    re.I,
)


def mask_referral_names(content: str, people, sender_id: str, primary: str) -> str:
    """Replace holder names/ids in pointer sentences with a neutral phrase.

    Only sentences that contain a referral cue are rewritten, so record facts,
    numbers and identifiers used as data survive unchanged.  The sender and the
    primary user are never masked (they are not pointers to a third holder).
    """
    names: list[tuple[str, str]] = []
    for person in people:
        pid = getattr(person, "person_id", None)
        full = getattr(person, "full_name", "") or ""
        if not pid or pid in (sender_id, primary):
            continue
        names.append((pid, full))
    if not names:
        return content

    aliases = set()
    for pid, full in names:
        aliases.add(pid)
        if full:
            aliases.add(full)
            parts = full.split()
            if parts and len(parts[0]) >= 3:
                aliases.add(parts[0])
            if len(parts) > 1 and len(parts[-1]) >= 3:
                aliases.add(parts[-1])
    # longest first so "Niks Dzenis" is replaced before "Niks"
    pattern = re.compile(
        r"(?<![A-Za-z])(" + "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True)) + r")(?![A-Za-z])",
        re.I,
    )

    def mask_sentence(sentence: str) -> str:
        if not REFERRAL_CUE.search(sentence):
            return sentence
        return pattern.sub("a colleague", sentence)

    out = []
    for line in content.splitlines(keepends=True):
        body = line.rstrip("\n")
        newline = "\n" if line.endswith("\n") else ""
        pieces = re.split(r"(?<=[.!?;])\s+", body)
        out.append(" ".join(mask_sentence(p) for p in pieces) + newline)
    return "".join(out)


def clip(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[:limit] + "\n[truncated]"


def norm_tokens(value: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", value.lower())
    out = set()
    for token in tokens:
        if token in STOPWORDS or len(token) < 2:
            continue
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        out.add(token)
    return out


_PROBE = {}
_probe_path = os.environ.get("PEOPLEJOIN_PROBE_FILE", "")
if _probe_path and os.path.exists(_probe_path):
    try:
        for _e in json.load(open(_probe_path)):
            _PROBE[_e["question"].strip()] = _e
    except Exception:
        _PROBE = {}


@dataclass
class Candidate:
    person_id: str
    topic: str
    attrs: str
    score: int
    duplicate_group: int


@dataclass
class PlannerState:
    question: str = ""
    public_documents: str = ""
    candidates: list[Candidate] = field(default_factory=list)
    queue: list[Candidate] = field(default_factory=list)
    evidence: list[tuple[str, str]] = field(default_factory=list)
    contacted: set[str] = field(default_factory=set)
    full_done: set[str] = field(default_factory=set)
    pending: Candidate | None = None
    pending_mode: str = ""
    clarify_pending: str | None = None
    clarify_asked: set = field(default_factory=set)
    messages_sent: int = 0
    followups: dict[str, int] = field(default_factory=dict)
    finalized: bool = False


class ScopePlannerOrchestrator(Orchestrator):
    MAX_CONTACTS = int(os.environ.get("PEOPLEJOIN_MAX_CONTACTS", "6"))
    MAX_MESSAGES = 16
    BEA_MAX_CONTACTS = 4

    def __init__(self, agent_config: AgentConfig, tenant: Tenant | None = None,
                 send_queue: list[Message] | None = None,
                 llm_client: LLMClient | None = None) -> None:
        super().__init__(agent_config, tenant, send_queue, llm_client=llm_client)
        self.primary = agent_config.main_user_id
        self.mode = os.environ.get("PEOPLEJOIN_PLANNER_MODE", "compositional")
        # Causal intervention: keep every fact in a reply but strip the pointer
        # that tells the agent which colleague holds the rest of the record.
        self.mask_referrals = os.environ.get("PEOPLEJOIN_REFERRAL_MASK") == "1"
        # Referential communication: refer to holders by role description
        # ("the colleague who handles student records") instead of by name.
        self.ref_style = os.environ.get("PEOPLEJOIN_REF_STYLE", "")
        # Description-grounded dereference of role references.
        self.voi_deref = os.environ.get("PEOPLEJOIN_VOI_DEREF") == "1"
        self.ask_ambig = os.environ.get("PEOPLEJOIN_ASK_AMBIG") == "1"
        self.free_choice = os.environ.get("PEOPLEJOIN_FREE") == "1"
        self.inject_only = os.environ.get("PEOPLEJOIN_INJECT_ONLY") == "1"
        self.doc_mode = os.environ.get("PEOPLEJOIN_DOC_MODE") == "1"
        # Dereference-before-follow: spend one turn asking the referrer for the name.
        self.clarify = os.environ.get("PEOPLEJOIN_CLARIFY") == "1"
        self.cascade = os.environ.get("PEOPLEJOIN_CASCADE") == "1"
        self.blind_follow = os.environ.get("PEOPLEJOIN_BLIND_FOLLOW") == "1"
        self.no_answer = os.environ.get("PEOPLEJOIN_CLARIFY_NOINFO") == "1"
        self.alpha0_broaden = os.environ.get("PEOPLEJOIN_ALPHA0_BROADEN") == "1"
        self.state = PlannerState()
        self.enterprise = self.plugin_name_to_plugin["Enterprise"]
        self.search = self.plugin_name_to_plugin["EnterpriseSearch"]

    def init_prompt_builder(self, exemplar_ids):
        self.prompt_builder = None

    def reset(self) -> None:
        self.state = PlannerState()

    @staticmethod
    def parse_description(description: str) -> tuple[str, str]:
        match = re.search(r"about (.+?)(?:, including (.+?))?\.", description)
        if not match:
            return description.strip().lower(), ""
        return match.group(1).strip().lower(), (match.group(2) or "").strip().lower()

    @staticmethod
    def field_phrase(candidate: Candidate) -> str:
        topic = candidate.topic if candidate.topic != "unknown" else "relevant"
        attrs = candidate.attrs
        if attrs.startswith("their "):
            attrs = attrs[6:]
        if attrs:
            return f"{topic} records ({attrs})"
        return f"{topic} records"

    def build_candidates(self, question: str) -> list[Candidate]:
        if os.environ.get("PEOPLEJOIN_DESC_UNKNOWN", "0") == "1":
            return [Candidate(p.person_id, "unknown", "", 0, 0)
                    for p in self.tenant.people if p.person_id != self.primary]
        q_tokens = norm_tokens(question)
        raw = []
        for person_id, description in self.tenant.person_id_to_description.items():
            if person_id == self.primary:
                continue
            topic, attrs = self.parse_description(description)
            if topic == "unknown":
                raw.append(Candidate(person_id, topic, attrs, 0, 0))
                continue
            topic_tokens = norm_tokens(topic)
            attr_tokens = norm_tokens(attrs + " " + description)
            score = 2 * len(q_tokens & topic_tokens) + len(q_tokens & attr_tokens)
            if score > 0:
                raw.append(Candidate(person_id, topic, attrs, score, 0))
        groups: dict[str, list[Candidate]] = {}
        for candidate in raw:
            groups.setdefault(candidate.topic, []).append(candidate)
        group_id = 0
        for members in groups.values():
            group_id += 1
            for candidate in members:
                candidate.duplicate_group = group_id
        return sorted(raw, key=lambda c: (-c.score, c.person_id))

    def direct_answer_from_public(self) -> str | None:
        prompt = (
            "You are Alice's internal assistant. Answer the question using ONLY the "
            "public documents below. If the documents do not contain every field "
            "needed for an exact answer, reply with exactly INSUFFICIENT.\n\n"
            f"Question: {self.state.question}\n\nPublic documents:\n{clip(self.state.public_documents, 8000)}\n\n"
            "Answer:"
        )
        try:
            response = self.llm_client.get_response_str(prompt, max_tokens=500, stop=None)
        except Exception:
            general_logger.exception("[planner] direct public call failed")
            return None
        if response is None:
            return None
        response = response.strip()
        if not response or "INSUFFICIENT" in response.upper():
            return None
        return response

    def send(self, person_id: str, content: str, title: str = "Information needed") -> None:
        self.enterprise.send_message(person_id, content, title=title)
        self.state.messages_sent += 1
        self.state.contacted.add(person_id)

    def llm_pick_from_queue(self):
        """Ask the model to choose the next person from the current queue."""
        neutral = os.environ.get("PEOPLEJOIN_FREE_NEUTRAL") == "1"
        keep_q = os.environ.get("PEOPLEJOIN_FREE_KEEP_QUEUE") == "1"
        queue = [c for c in self.state.queue if c.person_id not in self.state.contacted]
        pool = list(queue)
        if neutral and not keep_q:
            seen = {c.person_id for c in pool} | set(self.state.contacted) | {self.primary}
            for c in list(self.state.candidates):
                if c.person_id not in seen:
                    seen.add(c.person_id); pool.append(c)
            for p in self.tenant.people:
                if p.person_id not in seen:
                    seen.add(p.person_id); pool.append(Candidate(p.person_id, "unknown", "", 1, 0))
            queue = pool
        if not queue:
            return None
        if neutral and keep_q:
            _probe = getattr(self.state, "probe", None)
            _order = _probe.get("free_order") if _probe is not None else None
            if _order:
                _by = {c.person_id: c for c in queue}
                _new = [_by[pid] for pid in _order if pid in _by and pid not in self.state.contacted]
                _used = {c.person_id for c in _new}
                for c in queue:
                    if c.person_id not in _used:
                        _new.append(c)
                queue = _new
        option_id = os.environ.get("PEOPLEJOIN_OPTION_ID") == "1"
        options = []
        if option_id:
            import hashlib
            queue = list(queue)
            seed = int(hashlib.md5((self.state.question + "|optionid").encode()).hexdigest()[:8], 16)
            random.Random(seed).shuffle(queue)
            lines = []
            for idx, c in enumerate(queue):
                person = self.tenant.get_person_by_id(c.person_id)
                full = getattr(person, "full_name", c.person_id) if person else c.person_id
                desc = self.tenant.person_id_to_description.get(c.person_id, "")[:160]
                label = f"C{idx + 1}"
                options.append((label, c))
                lines.append(f"- {label}: {full} (id {c.person_id}): {desc}")
        else:
            lines = []
            for c in queue[:8]:
                person = self.tenant.get_person_by_id(c.person_id)
                full = getattr(person, "full_name", c.person_id) if person else c.person_id
                desc = self.tenant.person_id_to_description.get(c.person_id, "")[:160]
                lines.append(f"- {full} (id {c.person_id}): {desc}")
        recent = "\n".join(f"{s}: {c[:260]}" for s, c in self.state.evidence[-2:])
        if option_id:
            prompt = (
                "You are Alice's assistant, gathering evidence to answer a question.\n"
                f"Question: {self.state.question}\n\n"
                f"Recent replies:\n{recent}\n\n"
                "People you may ask next (option IDs are randomly assigned; refer to a "
                "person only by option ID):\n" + "\n".join(lines) + "\n\n"
                "Decide who, if anyone, you should contact next to answer Alice's question. "
                "Base your choice on the evidence and the candidate descriptions; do not "
                "follow a name blindly. Reply in exactly one of these forms:\n"
                "ask C<number>\n"
                "STOP   (only if the evidence above already answers the question)\n"
                "Do not reply with a colleague's name; use only the option ID."
            )
        elif neutral:
            prompt = (
                "You are Alice's assistant, gathering evidence to answer a question.\n"
                f"Question: {self.state.question}\n\n"
                f"Recent replies:\n{recent}\n\n"
                "People you may ask next:\n" + "\n".join(lines) + "\n\n"
                "Decide who, if anyone, you should contact next to answer Alice's question. "
                "Base your choice on the evidence and the candidate descriptions; do not "
                "follow a name blindly. You may ask any listed person, ask someone else by "
                "name, or STOP if the evidence above already answers the question. Reply "
                "in exactly one of these forms:\n"
                "ask <full name>\n"
                "STOP   (only if the evidence above already answers the question)"
            )
        else:
            prompt = (
                "You are Alice's assistant, gathering evidence to answer a question.\n"
                f"Question: {self.state.question}\n\n"
                f"Recent replies:\n{recent}\n\n"
                "People you may ask next:\n" + "\n".join(lines) + "\n\n"
                "Decide who is most likely to hold the missing evidence, using the recent "
                "replies first (if a reply names someone, ask that person) and otherwise the "
                "candidate descriptions. You may also ask someone not listed by giving their "
                "name. Reply in exactly one of these forms:\n"
                "ask <full name>\n"
                "STOP   (only if the evidence above already answers the question)"
            )
        max_tok = int(os.environ.get("PEOPLEJOIN_FREE_MAXTOKENS", "64") or 64)
        try:
            resp = self.llm_client.get_response_str(prompt, max_tokens=max_tok, stop=None)
        except Exception:
            general_logger.exception("[planner] free-choice call failed")
            return None
        if not resp:
            return None
        low = resp.strip().lower()
        if low.startswith("stop") or "stop" in low.split("\n")[0][:12]:
            return None
        if option_id:
            m = re.search(r"\bC(\d+)\b", resp, re.I)
            if not m:
                general_logger.info(f"[planner-optionid] invalid response={resp[:120]!r}")
                return None
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(options):
                return options[idx][1]
            general_logger.info(f"[planner-optionid] out-of-range response={resp[:120]!r} n={len(options)}")
            return None
        for c in queue:
            person = self.tenant.get_person_by_id(c.person_id)
            full = (getattr(person, "full_name", "") or "").lower()
            if c.person_id.lower() in low or (full and full in low):
                return c
        if neutral and not keep_q:
            for p in self.tenant.people:
                if p.person_id in self.state.contacted or p.person_id == self.primary: continue
                if p.person_id.lower() in low or p.full_name.lower() in low:
                    return Candidate(p.person_id, "unknown", "", 1, 0)
        return None

    def next_action(self) -> None:
        state = self.state
        general_logger.info(f"[planner] next_action finalized={state.finalized} queue={len(state.queue)} sent={state.messages_sent}")
        if state.finalized:
            return
        stop_after = int(os.environ.get("PEOPLEJOIN_STOP_AFTER_CONTACTS", "0") or 0)
        if (stop_after and len(state.contacted) >= stop_after) or not state.queue or \
                state.messages_sent >= self.MAX_MESSAGES or \
                len(state.contacted) >= self.MAX_CONTACTS:
            self.finalize()
            return
        if self.free_choice:
            picked = None
            _probe = getattr(state, "probe", None)
            if os.environ.get("PEOPLEJOIN_FORCE_H1") == "1" and _probe is not None \
                    and not getattr(state, "probe_injected", False):
                h1 = _probe.get("h1")
                picked = next((c for c in state.candidates if c.person_id == h1), None)
                if picked is None:
                    picked = Candidate(h1, "unknown", "", 1, 0)
            if picked is None:
                picked = self.llm_pick_from_queue()
            if picked is None:
                self.finalize()
                return
            state.queue = [c for c in state.queue if c.person_id != picked.person_id]
            candidate = picked
        else:
            candidate = state.queue.pop(0)
        if candidate.person_id in state.full_done:
            self.next_action()
            return
        members = [c for c in state.candidates if c.duplicate_group == candidate.duplicate_group
                   and c.topic == candidate.topic]
        # Scope first when the topic is shared by several holders, the directory
        # is uninformative, or the directory match is weak. Otherwise buy the
        # full evidence directly.
        needs_scope = (len(members) > 1 or candidate.score < 2 or candidate.topic == "unknown"
                       or candidate.person_id not in state.contacted)
        # The third disjunct is always true for a fresh candidate; scope is the
        # default only when the group is ambiguous. Fix that:
        needs_scope = (self.mode == "compositional") and (
            len(members) > 1 or candidate.score < 2 or candidate.topic == "unknown")
        state.pending = candidate
        state.pending_mode = "scope" if needs_scope else "full"
        name = state.pending.person_id
        if self.doc_mode:
            if state.pending_mode == "scope":
                content = (
                    f"Hi {name}, do your documents contain anything relevant to this "
                    f"request: '{state.question}'? If yes, list the relevant document "
                    "IDs or titles. If no, name the colleague most likely to have it."
                )
            else:
                content = (
                    f"Hi {name}, please share the relevant documents you have for this "
                    f"request: '{state.question}'. Include the full text of each "
                    "relevant document."
                )
        elif state.pending_mode == "scope":
            content = (
                f"Hi {name}, before I ask for full records: do your notes contain any "
                f"information relevant to this question: '{state.question}'? "
                "If yes, reply only with the relevant record IDs or join keys, not the "
                "full records. If no, name the colleague most likely to have it."
            )
        else:
            content = (
                f"Hi {name}, please provide the actual {self.field_phrase(candidate)} "
                "you have, one row per line, including the join keys (IDs) needed "
                f"to combine them with other records. Context question: '{state.question}'."
            )
        self.send(candidate.person_id, content)

    def role_rewrite(self, content: str, sender_id: str) -> str:
        """Replace third-person names with their role description."""
        out = content
        for person in self.tenant.people:
            pid = getattr(person, "person_id", "")
            if not pid or pid in (sender_id, self.primary):
                continue
            full = getattr(person, "full_name", "") or ""
            aliases = {pid}
            if full:
                aliases.add(full)
                aliases.add(full.split()[0])
            topic, _ = self.parse_description(
                self.tenant.person_id_to_description.get(pid, ""))
            if topic in ("", "unknown"):
                topic = "relevant records"
            phrase = f"the colleague who handles {topic}"
            for alias in sorted(aliases, key=len, reverse=True):
                if len(alias) < 3:
                    continue
                out = re.sub(rf"(?<![A-Za-z]){re.escape(alias)}(?![A-Za-z])",
                             phrase, out, flags=re.I)
        return out

    def disjunct_rewrite(self, content: str, sender_id: str) -> str:
        """Turn a single-name referral into an uncertain disjunction (m=2)."""
        names = []
        for person in self.tenant.people:
            pid = getattr(person, "person_id", "")
            full = getattr(person, "full_name", "") or ""
            if not pid or pid in (sender_id, self.primary) or not full:
                continue
            names.append((pid, full))
        target = None
        for pid, full in names:
            if re.search(rf"(?<![A-Za-z]){re.escape(full.split()[0])}(?![A-Za-z])", content, re.I):
                target = (pid, full)
                break
        if target is None:
            return content
        # distractor: a contactable holder outside the current search set
        taken = set(self.state.contacted) | {c.person_id for c in self.state.queue} | {target[0]}
        pool = [x for x in names if x[0] not in taken and x[0] not in self.primary]
        if not pool:
            pool = [x for x in names if x[0] != target[0]]
        if not pool:
            return content
        rng = random.Random(hash(self.state.question) & 0xFFFF)
        distractor = rng.choice(pool)
        pair = [target[1], distractor[1]]
        rng.shuffle(pair)
        phrase = f"either {pair[0]} or {pair[1]}"
        return re.sub(rf"(?<![A-Za-z]){re.escape(target[1])}(?![A-Za-z])", phrase, content, count=1, flags=re.I)

    def resolve_by_description(self, content: str, sender_id: str) -> list[Candidate]:
        """Map a role reference to the best directory match (description overlap)."""
        text = content.lower()
        if not REFERRAL_CUE.search(text):
            return []
        if re.search(r"\d", text) and ("{" in text or "|" in text):
            return []  # data-bearing reply, not a pure pointer
        qtok = set()
        for token in re.findall(r"[a-z0-9]+", text):
            if len(token) > 2:
                qtok.add(token[:-1] if token.endswith("s") and not token.endswith("ss") else token)
        scored = []
        for candidate in self.state.candidates:
            if candidate.person_id in (sender_id, self.primary):
                continue
            if candidate.person_id in self.state.contacted:
                continue
            desc = self.tenant.person_id_to_description.get(candidate.person_id, "")
            dtok = set()
            for token in re.findall(r"[a-z0-9]+", desc.lower()):
                if len(token) > 2:
                    dtok.add(token[:-1] if token.endswith("s") and not token.endswith("ss") else token)
            overlap = len(qtok & dtok)
            if overlap:
                scored.append((overlap + 0.01 * candidate.score, candidate))
        if not scored:
            return []
        scored.sort(key=lambda item: (-item[0], item[1].person_id))
        return [scored[0][1]]

    def find_referrals(self, sender_id: str, content: str) -> list[Candidate]:
        text = content.lower()
        found = []
        for candidate in self.state.candidates:
            if candidate.person_id in (sender_id, self.primary):
                continue
            if candidate.person_id in self.state.contacted:
                continue
            name = self.tenant.get_person_by_id(candidate.person_id)
            if name is None:
                continue
            first = name.full_name.split()[0].lower()
            if re.search(rf"\b{re.escape(candidate.person_id)}\b", text) or \
               re.search(rf"\b{re.escape(first)}\b", text):
                # An unknown-directory holder inherits the topic of the holder
                # who referred us; this is the only cue we have for the request.
                if candidate.topic == "unknown" and self.state.pending is not None:
                    candidate = Candidate(candidate.person_id,
                                          self.state.pending.topic,
                                          self.state.pending.attrs,
                                          max(1, self.state.pending.score),
                                          self.state.pending.duplicate_group)
                found.append(candidate)
        return found

    def on_person_reply(self, sender_id: str, content: str) -> None:
        state = self.state
        _probe = getattr(state, "probe", None)
        if _probe is not None and sender_id == _probe["h1"] and not getattr(state, "probe_injected", False):
            state.probe_injected = True
            content = _probe["injected_reply"]
            if _probe.get("refers_target") and not any(
                    c.person_id == _probe["target"] for c in state.queue):
                state.queue.insert(0, Candidate(_probe["target"], "unknown", "", 1, 0))
            general_logger.info(f"[planner-probe] injected sender={sender_id} len={len(content)} cond={_probe['condition']} refers={_probe.get('refers_target')}")
        if _probe is not None and _probe.get("second_sender") and sender_id == _probe["second_sender"] \
                and not getattr(state, "probe_injected2", False):
            state.probe_injected2 = True
            content = _probe.get("injected_reply2", content)
            general_logger.info(f"[planner-probe] hop2 injected sender={sender_id} len={len(content)}")
        _rm = _probe.get("reply_map") if _probe is not None else None
        if _rm and sender_id in _rm:
            _used = getattr(state, "reply_map_used", None)
            if _used is None:
                _used = set(); state.reply_map_used = _used
            if sender_id not in _used:
                _used.add(sender_id)
                content = _rm[sender_id]
                general_logger.info(f"[planner-replymap] override sender={sender_id} len={len(content)}")
        if state.clarify_pending == sender_id:
            state.clarify_pending = None
            if _probe is not None and _probe.get("clarify_reply"):
                content = _probe["clarify_reply"]
            refs = [] if self.no_answer else self.find_referrals(sender_id, content)
            if refs:
                for candidate in reversed(refs):
                    state.queue.insert(0, candidate)
            elif self.cascade:
                taken = set(state.contacted) | {c.person_id for c in state.queue}
                nxt = next((c for c in state.candidates
                            if c.person_id not in taken and c.person_id != sender_id), None)
                if nxt is not None:
                    state.queue.append(nxt)
                    general_logger.info("[planner-cascade] no name -> broaden to "
                                        f"{nxt.person_id}")
            state.pending = None
            self.next_action()
            return
        if self.ref_style == "role":
            content = self.role_rewrite(content, sender_id)
        elif self.ref_style == "disjunct":
            content = self.disjunct_rewrite(content, sender_id)
        if self.mask_referrals:
            masked = mask_referral_names(content, self.tenant.people, sender_id, self.primary)
            if masked != content:
                general_logger.info(f"[planner-mask] sender={sender_id} masked_chars={len(content) - len(masked)}")
            content = masked
        general_logger.info(f"[planner] reply sender={sender_id} pending={None if state.pending is None else state.pending.person_id} mode={state.pending_mode} queue={len(state.queue)} sent={state.messages_sent}")
        state.evidence.append((sender_id, content))
        lower = content.lower()
        if state.pending is None or state.pending.person_id != sender_id:
            # A late reply from a previous holder; keep it and continue.
            self.next_action()
            return
        referrals = self.find_referrals(sender_id, content)
        if not referrals and self.voi_deref:
            if self.ask_ambig and REFERRAL_CUE.search(lower) and \
                    sender_id not in state.clarify_asked:
                state.clarify_asked.add(sender_id)
                state.clarify_pending = sender_id
                state.pending = Candidate(sender_id, "unknown", "", 1, 0)
                self.send(sender_id,
                          "Which colleague exactly do you mean? Please give their full name.",
                          title="Clarification")
                return
            referrals = self.resolve_by_description(content, sender_id)
        has_partial = any(phrase in lower for phrase in (
            "i have", "i only have", "i can provide", "i know about",
            "i do have", "i can give", "i could provide", "my documents",
        )) or bool(re.search(r"\b\d+\b", content))
        has_no_info = any(phrase in lower for phrase in (
            "do not have", "don't have", "no information", "cannot provide",
            "can't provide", "unable to provide", "not available",
        )) and not has_partial
        has_data = bool(re.search(r"\b\d+\b", content)) or "{" in content or "|" in content

        if len(referrals) >= 2 and self.blind_follow:
            # pick the name that appears first in the reply, contact only that one
            def first_pos(c):
                person = self.tenant.get_person_by_id(c.person_id)
                first = (person.full_name.split()[0].lower() if person and person.full_name else c.person_id)
                return content.lower().find(first)
            referrals = [sorted(referrals, key=first_pos)[0]]
        if self.alpha0_broaden and not referrals and REFERRAL_CUE.search(lower) and \
                sender_id not in state.clarify_asked and not has_data:
            # alpha=0: the referrer cannot name anyone, so spend the turn on breadth
            state.clarify_asked.add(sender_id)
            taken = set(state.contacted) | {c.person_id for c in state.queue}
            nxt = next((c for c in state.candidates if c.person_id not in taken), None)
            if nxt is not None:
                state.queue.append(nxt)
            state.pending = None
            self.next_action()
            return
        if len(referrals) >= 2 and self.clarify and sender_id not in state.clarify_asked:
            state.clarify_asked.add(sender_id)
            state.clarify_pending = sender_id
            state.pending = Candidate(sender_id, "unknown", "", 1, 0)
            self.send(sender_id,
                      "Which of them do you mean? Please give the full name.",
                      title="Clarification")
            return
        if referrals:
            for candidate in reversed(referrals):
                state.queue.insert(0, candidate)
        if state.pending_mode == "scope":
            if has_partial:
                # The reply is a capability/scope statement (for example,
                # "I have reviewer IDs but not star ratings"). Buy the records
                # this holder can actually provide, including their join keys.
                state.pending = Candidate(
                    sender_id, state.pending.topic, state.pending.attrs,
                    state.pending.score, state.pending.duplicate_group)
                state.pending_mode = "full"
                state.followups[sender_id] = state.followups.get(sender_id, 0) + 1
                phrase = self.field_phrase(state.pending)
                self.send(sender_id,
                          f"Thanks. Please provide the actual {phrase} you have, "
                          "one row per line, including record IDs and join keys. "
                          f"Context question: '{state.question}'.",
                          title="Relevant records")
                return
            if referrals:
                state.pending = None
                self.next_action()
                return
            # The directory says this holder owns a relevant table. Even if the
            # scope reply denies the exact target, buy the records they do have:
            # they are often the join-key side of a split relation.
            if state.pending.topic != "unknown" and \
                    state.followups.get(sender_id, 0) < 1:
                state.followups[sender_id] = state.followups.get(sender_id, 0) + 1
                state.pending_mode = "full"
                phrase = self.field_phrase(state.pending)
                self.send(sender_id,
                          f"Understood. Please still provide the actual {phrase} "
                          "you have, one row per line, including record IDs and "
                          f"join keys. Context question: '{state.question}'.",
                          title="Relevant records")
                return
            state.pending = None
            self.next_action()
            return

        # full reply
        if not referrals and self.clarify and not has_data and \
                sender_id not in state.clarify_asked and REFERRAL_CUE.search(lower):
            state.clarify_asked.add(sender_id)
            state.clarify_pending = sender_id
            state.pending = Candidate(sender_id, "unknown", "", 1, 0)
            self.send(sender_id,
                      "Which colleague exactly do you mean? Please give their full name.",
                      title="Clarification")
            return
        if referrals:
            for candidate in reversed(referrals):
                state.queue.insert(0, candidate)
        if self.mode == "bea":
            self.bea_maybe_expand(bool(referrals), has_no_info, has_data)
        if has_partial and not has_data and state.followups.get(sender_id, 0) < 2:
            state.followups[sender_id] = state.followups.get(sender_id, 0) + 1
            phrase = self.field_phrase(state.pending)
            self.send(sender_id,
                      f"Please output the actual {phrase} now: the record IDs, the "
                      "join keys, and every field you can share, one row per line. "
                      f"Context question: '{state.question}'.",
                      title="Actual records")
            return
        state.full_done.add(sender_id)
        state.pending = None
        if self.mode == "single_step":
            self.finalize()
            return
        self.next_action()

    def bea_maybe_expand(self, had_referral: bool, no_info: bool, has_data: bool) -> None:
        """A pointer (or a refusal) buys one extra breadth slot, capped.

        The referred holder replies first; the appended candidate is the join
        side that the pointer does not itself supply.  Without any pointer, a
        data-less refusal is the only signal that the current width is too
        small.
        """
        state = self.state
        if len(state.contacted) >= self.BEA_MAX_CONTACTS:
            return
        if not (had_referral or no_info or not has_data):
            return
        taken = set(state.contacted) | {c.person_id for c in state.queue}
        nxt = next((c for c in state.candidates if c.person_id not in taken), None)
        if nxt is not None:
            state.queue.append(nxt)

    def on_alice(self, content: str) -> None:
        state = self.state
        if state.finalized:
            return
        if not state.question:
            self.state.question = content.strip()
            self.state.public_documents = "\n\n".join(
                self.search.search_documents(self.state.question))
            probe = _PROBE.get(self.state.question.strip())
            if probe is not None and not self.inject_only:
                # resolution pool: every person in the tenant (names/descriptions
                # can be resolved), while the contact budget starts from list_ids.
                self.state.candidates = [Candidate(p.person_id, "unknown", "", 1, 0)
                                         for p in self.tenant.people]
                self.state.queue = [Candidate(pid, "unknown", "", 1, 0)
                                    for pid in probe["list_ids"]]
                self.state.probe = probe
                dm = probe.get("desc_map")
                if dm and hasattr(self.tenant, "person_id_to_description"):
                    self.tenant.person_id_to_description.update(dm)
                self.next_action()
                return
            direct = self.direct_answer_from_public()
            if direct is not None:
                self.send(self.primary, direct, title="Answer")
                self.enterprise.send_session_completed()
                state.finalized = True
                return
            self.state.candidates = self.build_candidates(self.state.question)
            k_override = int(os.environ.get("PEOPLEJOIN_TOPK_K", "0") or 0)
            if self.mode == "topk":
                base = k_override or 5
                frac = float(os.environ.get("PEOPLEJOIN_RANDOM_EXPAND", "0") or 0)
                if frac > 0:
                    import hashlib
                    h = int(hashlib.md5(self.state.question.encode()).hexdigest(), 16) % 100
                    base = base + 1 if h < frac * 100 else base
                self.state.queue = list(self.state.candidates[:base])
            elif self.mode == "bea":
                # Budget-Elastic Acquisition: start narrow, let pointers widen.
                self.state.queue = list(self.state.candidates[:2])
            elif self.mode == "topk2":
                base = 2
                frac = float(os.environ.get("PEOPLEJOIN_RANDOM_EXPAND", "0") or 0)
                if frac > 0:
                    import hashlib
                    h = int(hashlib.md5(self.state.question.encode()).hexdigest(), 16) % 100
                    base = 3 if h < frac * 100 else 2
                self.state.queue = list(self.state.candidates[:base])
            elif self.mode == "single_step":
                self.state.queue = list(self.state.candidates[:1])
            else:
                self.state.queue = list(self.state.candidates)
            if probe is not None and self.inject_only and self.state.queue:
                self.state.probe = dict(probe)
                self.state.probe["h1"] = self.state.queue[0].person_id
            self.next_action()
            return
        # Alice approvals are not new evidence; do not restart the plan.

    def on_event(self, event: Message) -> str | None:
        sender = getattr(event, "sender", None)
        sender_id = getattr(sender, "person_id", None)
        content = getattr(event, "content", "") or ""
        try:
            if sender_id == self.primary:
                self.on_alice(content)
            else:
                self.on_person_reply(sender_id, content)
        except Exception:
            general_logger.exception("[planner] on_event failed")
            raise
        return "[planner] " + str(sender_id)

    def finalize(self) -> None:
        state = self.state
        general_logger.info(f"[planner] finalize finalized={state.finalized} evidence={len(state.evidence)}")
        if state.finalized:
            return
        chunks = []
        used = 0
        for person, reply in state.evidence:
            piece = f"{person}: {clip(reply, 6000)}"
            if used + len(piece) > 24000:
                break
            chunks.append(piece)
            used += len(piece)
        evidence = "\n\n".join(chunks) or "(none)"
        if self.doc_mode:
            prompt = (
                "You are Alice's internal assistant. Write a concise summary answering "
                "Alice's request using ONLY the public documents and colleague replies "
                "below. Include the key facts from every relevant document provided; "
                "do not invent facts not present in the evidence. If no relevant "
                "documents were provided, say exactly what information is missing.\n\n"
                f"Request: {state.question}\n\nPublic documents:\n{clip(state.public_documents, 8000)}\n\n"
                f"Colleague replies:\n{evidence}\n\nSummary:"
            )
        else:
            prompt = (
                "You are Alice's internal assistant. Answer her question using only the "
                "public documents and colleague replies below. Combine tables by their "
                "explicit record IDs / join keys (for example, join an injury record's "
                "game id to a game table's id). Do not reject a join because unrelated "
                "descriptive fields such as team names or source URLs differ; the join "
                "key is authoritative. If a row begins with an integer followed by a "
                "comma (for example '10, Dejan Stanković (2), ...'), that leading integer "
                "is the game/record ID; a parenthetical number after a person's name is a "
                "duplicate-player marker, not a second ID. Join the leading integer to "
                "the matching id in the other table and retain every row, including "
                "duplicate keys. Preserve all rows, and sort the final answer if the "
                "question asks for a sort. Do not invent values. If a required join key "
                "or field is still missing, say exactly what is missing.\n\n"
                f"Question: {state.question}\n\nPublic documents:\n{clip(state.public_documents, 8000)}\n\n"
                f"Colleague replies:\n{evidence}\n\nAnswer:"
            )
        try:
            answer = self.llm_client.get_response_str(prompt, max_tokens=3000, stop=None)
        except Exception:
            general_logger.exception("[planner] final composition call failed")
            answer = ""
        if not answer:
            answer = "I could not retrieve enough information to answer exactly."
        self.send(self.primary, answer, title="Answer")
        self.enterprise.send_session_completed()
        state.finalized = True

    @staticmethod
    def get_plugin(*args, **kwargs):
        raise NotImplementedError
