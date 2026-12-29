"""Answer questions about order, such as "what happened before the bag was left?"

The language model never sees the video. It can only call the lookups below, which read stored
events and frames, and its answer must name the records it used. The times shown to the user come
from those records and never from the model's own words.
"""

import json
import re
from dataclasses import dataclass, field

import httpx
import psycopg

from rewind.config import Settings
from rewind.search.frames import search
from rewind.search.moments import Moment, events, frame_moments, offset
from rewind.vision.embedder import ClipEmbedder

MAX_STEPS = 6
NEAREST = 5  # events to show on one side of a moment

_REF = re.compile(r"\b[EF]\d+\b")
# The refs mean nothing to the user, so they are taken out of the text.
_REFS = re.compile(r"\s*\(?(refs?:?\s*)?\b[EF]\d+\b(\s*,\s*[EF]\d+)*\)?", re.IGNORECASE)

SYSTEM = """You answer questions about one security camera recording that is {length} long.
You cannot see the video. Use the tools to look things up. Never guess.

list_events reads a log of what people did. look_for finds pictures by what they look like, such \
as clothing, colours or objects.

How to work:
1. Find X, the event that the question mentions, with list_events. If it is not an event, use \
look_for.
2. For "before X" or "after X", call events_around with the ref of X. It returns the closest \
events first.
3. Then call give_answer with one or two short plain sentences, and the refs of the records that \
show it, most important first. Do not include the ref of X itself. The user cannot see the \
records, so do not mention them, refs or seconds in the sentences.
4. If the records do not answer the question, call give_answer with found set to false.

"Person 4" is a track number, not a name. The same person may get a new number after going out \
of view."""


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOLS = [
    _tool(
        "list_events",
        "List recorded events in time order.",
        {
            "type": {
                "type": "string",
                "enum": [
                    "object_left",
                    "object_removed",
                    "person_appeared",
                    "person_gone",
                    "zone_entered",
                ],
                "description": "Only this kind of event. Leave out for all kinds.",
            },
        },
        [],
    ),
    _tool(
        "events_around",
        "List the events closest in time before or after one record, closest first.",
        {
            "ref": {"type": "string", "description": "A ref from another tool, such as E12"},
            "direction": {"type": "string", "enum": ["before", "after"]},
        },
        ["ref", "direction"],
    ),
    _tool(
        "look_for",
        "Find moments that look like a description.",
        {"description": {"type": "string"}},
        ["description"],
    ),
    _tool(
        "give_answer",
        "Finish with the answer.",
        {
            "found": {"type": "boolean"},
            "answer": {"type": "string"},
            "refs": {"type": "array", "items": {"type": "string"}},
        },
        ["found", "answer", "refs"],
    ),
]


@dataclass
class AgentAnswer:
    found: bool
    text: str
    moments: list[Moment]
    steps: list[str] = field(default_factory=list)  # what it looked up, to show the user


class AgentUnavailable(Exception):
    """The language model is not running, or gave nothing usable."""


class Agent:
    def __init__(
        self,
        conn: psycopg.Connection,
        embedder: ClipEmbedder,
        settings: Settings,
        client: httpx.Client | None = None,
    ):
        self._conn = conn
        self._embedder = embedder
        self._settings = settings
        self._client = client or httpx.Client(
            base_url=settings.ollama_url, timeout=settings.agent_timeout_s
        )

    def ask(self, question: str, video_id: int) -> AgentAnswer:
        (length,) = self._conn.execute(
            "SELECT duration_s FROM videos WHERE id = %s", (video_id,)
        ).fetchone()
        messages = [
            {"role": "system", "content": SYSTEM.format(length=f"{length:.0f} seconds")},
            {"role": "user", "content": question},
        ]
        seen: dict[str, Moment] = {}
        steps: list[str] = []
        for _ in range(MAX_STEPS):
            reply = self._chat(messages)
            messages.append(reply)
            calls = reply.get("tool_calls") or []
            if not calls:
                # Small models often write the answer as text in place of calling give_answer. It
                # goes through the same check: it must name records that a tool returned.
                text = reply.get("content") or ""
                answer, problem = self._check(
                    {"found": True, "answer": text, "refs": _REF.findall(text)},
                    seen,
                    steps,
                )
                if answer:
                    return answer
                messages.append({"role": "user", "content": problem})
                continue
            for call in calls:
                name = call["function"]["name"]
                args = call["function"].get("arguments") or {}
                if isinstance(args, str):
                    args = _parse(args)
                if name == "give_answer":
                    answer, problem = self._check(args, seen, steps)
                    if answer:
                        return answer
                    output = problem
                else:
                    try:
                        output = self._look_up(name, args, video_id, seen, steps)
                    except (KeyError, TypeError, ValueError) as error:
                        output = f"Error: {error}"
                messages.append({"role": "tool", "tool_name": name, "content": output})
        raise AgentUnavailable("The agent did not reach an answer.")

    def _chat(self, messages: list[dict]) -> dict:
        try:
            response = self._client.post(
                "/api/chat",
                json={
                    "model": self._settings.agent_model,
                    "messages": messages,
                    "tools": TOOLS,
                    "stream": False,
                    # The same question should get the same answer.
                    "options": {"temperature": 0, "seed": 1, "num_ctx": 8192, "num_predict": 400},
                    "keep_alive": "30m",
                },
            )
            response.raise_for_status()
            return response.json()["message"]
        except (httpx.HTTPError, KeyError, ValueError) as error:
            raise AgentUnavailable(f"The language model did not answer: {error}") from error

    def _look_up(
        self, name: str, args: dict, video_id: int, seen: dict[str, Moment], steps: list[str]
    ) -> str:
        if name == "list_events":
            kind = args.get("type") or None
            found = events(self._conn, video_id=video_id, types=[kind] if kind else None)
            steps.append(f"Read the event log{f' for {kind}' if kind else ''}")
            # Keep the prompt short.
            rows = [(f"E{m.event_id}", m) for m in found[:40]]
        elif name == "events_around":
            anchor = seen.get(str(args["ref"]))
            if anchor is None:
                return "Error: ref must name a record from the tools, such as E12."
            before = args.get("direction") == "before"
            found = [
                m
                for m in events(self._conn, video_id=video_id)
                if m.event_id != anchor.event_id and (m.t < anchor.t if before else m.t >= anchor.t)
            ]
            # Working this out here, and not in the prompt, spares a small model the arithmetic.
            found.sort(key=lambda m: abs(m.t - anchor.t))
            steps.append(f"Read what came {args['direction']} {offset(anchor.t)}")
            rows = [(f"E{m.event_id}", m) for m in found[:NEAREST]]
        elif name == "look_for":
            description = str(args["description"])
            hits = search(
                self._conn,
                self._embedder.embed_text(description),
                self._embedder.name,
                k=self._settings.top_k,
                gap_s=self._settings.merge_gap_s,
                video_id=video_id,
            )
            hits = [h for h in hits if h.margin >= self._settings.match_margin]
            steps.append(f'Looked for "{description}"')
            rows = [(f"F{round(m.t)}", m) for m in frame_moments(self._conn, hits)]
            for _, m in rows:
                m.text = f'Looks like "{description}"'
        else:
            return f"Error: there is no tool called {name}"
        seen.update(rows)
        if not rows:
            return "Nothing recorded."
        return "\n".join(f"{ref}: at second {m.t:.0f} ({offset(m.t)}), {m.text}" for ref, m in rows)

    def _check(
        self, args: dict, seen: dict[str, Moment], steps: list[str]
    ) -> tuple[AgentAnswer | None, str]:
        """Accept an answer only if it rests on records that a tool really returned."""
        text = _REFS.sub("", str(args.get("answer") or "")).strip()
        found = args.get("found") in (True, "true", "True")
        refs = args.get("refs") or []
        if isinstance(refs, str):
            refs = [refs]
        moments = [seen[r] for r in dict.fromkeys(map(str, refs)) if r in seen]
        if not found:
            if not steps:
                return None, "Error: look something up before saying nothing was found."
            return AgentAnswer(False, text or "No match found.", [], steps), ""
        if not moments:
            if not seen:
                return None, "Error: look something up first."
            # Naming the choices matters: told only that refs are missing, a small model gives up.
            choices = ", ".join(list(seen)[-10:])
            return None, (
                "Error: call give_answer with that answer, and in refs the records that show it."
                f" Choose from: {choices}"
            )
        return AgentAnswer(True, text, moments[: self._settings.top_k], steps), ""


def _parse(text: str) -> dict:
    try:
        args = json.loads(text)
    except ValueError:
        return {}
    return args if isinstance(args, dict) else {}
