"""MCP meta-tools, driven by the router instead of by the model.

A client (Open WebUI is the production one) can be connected to an MCP proxy
that exposes a handful of flat tools plus two meta-tools: `find_tool` (semantic
lookup over the whole catalogue) and `run_tool` (execute any catalogue tool by
name). That is the only way to reach the tools that are deliberately kept off
the flat surface -- math_eval and the rest of SymPy, browser automation, Tor,
the model council, media ingest.

On this board the 1.2B tool model cannot drive that indirection. Measured with
`tool_choice` forced to the single schema (30 Nov 2026): `find_tool` 0/3 and
`run_tool` 0/3, it answers in prose instead of calling anything -- the same
"tool_choice is advisory on this template" failure that made 128 x 2
unreliable. Qwen3-1.7B fills a JSON arguments object 2/2, but emits the call
as content even when forced.

So the router drives the two hops and the model only fills one JSON object:

  discover  question -> the router emits `find_tool {"query": <capability>}`
  invoke    matched schemas -> the RAG model returns {"tool", "arguments"}
            -> the router validates them and emits `run_tool`

Nothing is computed in this stack: the call is executed by the MCP server the
client is already connected to, so `math_eval` stays exact and the catalogue
stays in one place. A tool that is already in the client's surface (web_search,
send_message, ...) never takes this path: using the flat tool directly is
cheaper and the model calls it well.
"""

from __future__ import annotations

import json
import re

import files

# ---------------------------------------------------------------- capabilities
# (pattern, probe suffixes, find_tool query)
#
# `probe` answers "is this capability already in the client's surface?" -- if
# any tool name ends with one of the probes there is nothing to discover. The
# query is the ACTION, in English, as find_tool's own schema asks for.
CAPABILITIES = (
    # An explicit expression wins over every other reading: "risolvi 3*4" is
    # arithmetic, not an equation.
    (re.compile(r"\d+\s*[x×*]\s*\d+|\d+\s*[+]\s*\d+|\b(calcol\w*|quanto fa|quant'è|"
                r"aritmetic\w*|percentual\w*|sconto|il doppio|la metà|il triplo|"
                r"lo sconto|prezzo scontato)\b", re.I),
     ("math_eval", "calculate", "calculator"),
     "calculate an arithmetic expression exactly"),
    (re.compile(r"\b(risolvi|risolvere|equazion\w*|sistema di equazioni|incognit\w*|radici)\b",
                re.I),
     ("math_solve", "solve_equation"),
     "solve an equation or a system exactly"),
    (re.compile(r"\b(semplific\w*|svilupp\w*|fattorizz\w*|derivat\w*|integral\w*|"
                r"limite|polinomi\w*|simbolico)\b", re.I),
     ("math_algebra",),
     "symbolic algebra simplify, expand, factor, derivative, integral"),
    (re.compile(r"\b(matrice|matrici|determinante|autovalori|inversa|rango|"
                r"algebra lineare)\b", re.I),
     ("math_matrix",),
     "matrix determinant inverse eigenvalues linear algebra"),
    (re.compile(r"\b(mediana|varianza|deviazione standard|percentile|quantile)\b", re.I),
     ("math_stats",),
     "statistics mean median variance standard deviation quantile"),
    (re.compile(r"\b(clicca|compila|screenshot|naviga|apri il sito|browser|"
                r"estrai dal sito|pagina web interattiva)\b", re.I),
     ("browser_", "navigate_page", "click", "fill_form"),
     "browser automation navigate click fill take a screenshot"),
    (re.compile(r"\b(tor|dark ?web|\.onion|sicry)\b", re.I),
     ("sicry_",),
     "Tor dark web OSINT search"),
    (re.compile(r"\b(documentazione|api reference|context7)\b", re.I),
     ("resolve-library-id", "query-docs"),
     "library documentation and API reference"),
    (re.compile(r"\b(parere|second opinion|un altro modello|consiglio di un modello)\b",
                re.I),
     ("ask", "ask_all", "list_council"),
     "ask another LLM for an opinion"),
    (re.compile(r"\b(trascri\w*|sottotitol\w*|podcast|youtube|audio|video)\b", re.I),
     ("klaket_",),
     "transcribe audio or video and extract subtitles"),
)

# A question that asks for a quantity, over evidence that states a relation
# between numbers, needs a calculation even when the question itself has no
# expression: "quanto è lungo il corridoio?" + "il doppio è la lunghezza della
# gemella". This is the `multihop` case that a 1.7B answers by quoting both
# snippets and never multiplying.
QUANTITY_RE = re.compile(r"\b(quanto|quanti|quanta|quante|in metri|in euro|in kg|in cm|"
                         r"totale|prezzo finale|differenza)\b", re.I)
RELATION_RE = re.compile(r"\b(il doppio|la metà|il triplo|il quadruplo|\d+\s*volte|"
                         r"percentuale|sconto|in più|in meno)\b", re.I)


def evidence_query(question: str, evidence: str) -> str | None:
    """The calculation an evidence set implies, when the question asks for a number."""
    if not evidence or not QUANTITY_RE.search(question or ""):
        return None
    if not RELATION_RE.search(evidence):
        return None
    return "calculate an arithmetic expression exactly"


def _names(tools: list) -> list[str]:
    out = []
    for entry in tools or []:
        fn = (entry or {}).get("function") or entry or {}
        name = fn.get("name")
        if isinstance(name, str):
            out.append(name)
    return out


def _schemas(tools: list) -> dict:
    """{name: parameter schema} for every tool in the client's surface."""
    out = {}
    for entry in tools or []:
        fn = (entry or {}).get("function") or entry or {}
        name = fn.get("name")
        if isinstance(name, str):
            params = fn.get("parameters") or fn.get("inputSchema") or {}
            out[name] = params if isinstance(params, dict) else {}
    return out


def suffix_name(tools: list, suffix: str) -> str | None:
    """The client's spelling of a tool: `find_tool` or `mcp-tools-lite_find_tool`."""
    for name in _names(tools):
        if name == suffix or name.endswith("_" + suffix):
            return name
    return None


def capability(text: str, tools: list):
    """(probe-query) for the capability this question needs, or None.

    None when the capability is already reachable flat (`math_eval` in the
    surface, `web_search`, ...): the meta-tool round trip would only add hops.
    """
    if not text:
        return None
    present = _names(tools)
    for pattern, probes, query in CAPABILITIES:
        if not pattern.search(text):
            continue
        if any(name == p or name.endswith("_" + p) or p in name for name in present
               for p in probes):
            return None
        return query
    return None


# ------------------------------------------------------------------ tool state
def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or "") for p in content
                         if isinstance(p, dict))
    return "" if content is None else str(content)


def call_for(messages: list, call_id: str):
    """The assistant tool call a `role: tool` message answers, if any."""
    if not call_id:
        return None
    for message in reversed(messages or []):
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict) and call.get("id") == call_id:
                fn = call.get("function") or {}
                return {"name": fn.get("name"), "arguments": fn.get("arguments")}
    return None


def result_count(messages: list) -> int:
    return sum(1 for m in messages or [] if isinstance(m, dict) and m.get("role") == "tool")


def parse_matched(text: str) -> list[dict]:
    """The tool schemas out of a find_tool result (`{"matched": [...]}`)."""
    text = (text or "").strip()
    start = text.find("{")
    if start < 0:
        return []
    try:
        payload = json.loads(text[start:])
    except Exception:
        # A client may still hand us a capped reply: close the array/object at
        # the last complete match instead of giving up on the whole result.
        cut = text.rfind("}]}")
        if cut < 0:
            return []
        try:
            payload = json.loads(text[start:cut + 3] + "}")
        except Exception:
            return []
    matched = payload.get("matched") if isinstance(payload, dict) else None
    if not isinstance(matched, list):
        return []
    out = []
    for item in matched:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            out.append(item)
    return out


def state(messages: list, tools: list, question: str, evidence: str = ""):
    """What the router should do with the meta-tools on this turn.

    Returns None, or {"action": "discover"|"invoke", ...}. `invoke` carries the
    schemas found by find_tool, so the next hop needs no history re-parsing.
    """
    find = suffix_name(tools, "find_tool")
    run = suffix_name(tools, "run_tool")
    if not find or not run:
        return None
    last = (messages or [{}])[-1] if messages else {}
    if isinstance(last, dict) and last.get("role") == "tool":
        call = call_for(messages, last.get("tool_call_id"))
        if call and call.get("name") == find:
            matched = parse_matched(_text_of(last.get("content")))
            if matched:
                return {"action": "invoke", "find": find, "run": run,
                        "matched": matched, "question": question,
                        "evidence": evidence}
            return None
        # Any other tool result falls through: the answer may still need a
        # calculation over what that tool returned.
    already = any((c.get("function") or {}).get("name") == find
                  for m in messages or [] if isinstance(m, dict)
                  for c in (m.get("tool_calls") or []) if isinstance(c, dict))
    if already:
        # One discovery per conversation: a second one would loop.
        return None
    if result_count(messages):
        query_ = evidence_query(question, evidence)
        if not query_ or capability(question, tools) is not None:
            return None
        return {"action": "discover", "find": find, "query": query_}
    query = capability(question, tools)
    if not query:
        return None
    return {"action": "discover", "find": find, "query": query}


# ------------------------------------------------------------------- the args
ARGS_SYSTEM = (
    "You are a tool-call compiler. Reply ONLY with a JSON object, no markdown "
    "and no text outside the JSON, shaped as "
    "{\"tool\": \"<name>\", \"arguments\": {...}}. Choose exactly ONE tool from "
    "the list and fill its parameters. If a calculation is needed, write the "
    "arithmetic expression using the NUMBERS from the context (for example "
    "\"128*2\"): never compute mentally and never invent variable names. Use only "
    "numbers that appear in the question or in the context."
)


def arguments_prompt(matched: list[dict], question: str, limit: int = 2,
                     evidence: str = "") -> list[dict]:
    lines = []
    for item in (matched or [])[:limit]:
        schema = item.get("inputSchema") or item.get("input_schema") or {}
        props = schema.get("properties") if isinstance(schema, dict) else None
        required = schema.get("required") if isinstance(schema, dict) else None
        params = []
        for key, spec in (props or {}).items():
            desc = (spec or {}).get("description") if isinstance(spec, dict) else ""
            params.append("%s (%s)%s" % (key, (spec or {}).get("type", "any"),
                                         (": " + desc) if desc else ""))
        lines.append("- %s: %s\n  parameters: %s%s"
                     % (item.get("name"),
                        " ".join(str(item.get("description") or "").split())[:400],
                        "; ".join(params) or "none",
                        ("\n  required: " + ", ".join(required)) if required else ""))
    context = ("\n\nContext:\n%s" % evidence.strip()[:2400]) if evidence.strip() else ""
    # The path contract travels with the compiler prompt: a tool that opens a
    # file must receive the path every container can see.
    return [
        {"role": "system", "content": ARGS_SYSTEM + "\n\n" + files.blurb()},
        {"role": "user", "content": "Available tools:\n%s%s\n\nQuestion:\n%s\n\n"
                                    "Reply with the JSON only."
         % ("\n".join(lines), context, question)},
    ]


def extract_json(text: str):
    """First balanced JSON object in a model answer (fences and prose tolerated)."""
    text = text or ""
    for opener in ("{", "["):
        start = text.find(opener)
        if start < 0:
            continue
        depth, quote, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if quote:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == "\"":
                    quote = False
                continue
            if ch == "\"":
                quote = True
            elif ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except Exception:
                        break
    return None


def _coerce(value, spec):
    kind = (spec or {}).get("type") if isinstance(spec, dict) else None
    if kind == "integer":
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.strip().lstrip("-").isdigit():
            return int(value.strip())
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return None
    if kind == "number":
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return value
        try:
            return float(str(value).replace(",", "."))
        except Exception:
            return None
    if kind == "boolean":
        if isinstance(value, bool):
            return value
        if str(value).lower() in ("true", "false"):
            return str(value).lower() == "true"
        return None
    if kind == "array":
        return value if isinstance(value, list) else None
    if kind == "object":
        return value if isinstance(value, dict) else None
    return value if isinstance(value, str) else (str(value) if value is not None else None)


def validate_args(schema: dict, args) -> dict | None:
    """Keep only declared keys, coerce types, enforce `required`."""
    if not isinstance(args, dict):
        return None
    props = (schema or {}).get("properties") or {}
    required = (schema or {}).get("required") or []
    clean = {}
    for key, value in args.items():
        if props and key not in props:
            continue
        value = _coerce(value, props.get(key))
        if value is not None:
            clean[key] = value
    if any(key not in clean for key in required):
        return None
    return clean or None


def pick(payload, matched: list[dict]):
    """(tool_name, arguments) out of the model's JSON, validated against a schema."""
    if not isinstance(payload, dict):
        return None
    names = [item["name"] for item in matched]
    name = payload.get("tool") or payload.get("name")
    args = payload.get("arguments") if "arguments" in payload else None
    if args is None and isinstance(payload.get("parameters"), dict):
        args = payload["parameters"]
    if name is None and len(names) == 1:
        # The model answered with the bare arguments object: acceptable when
        # find_tool returned exactly one tool.
        name, args = names[0], payload
    if not isinstance(name, str):
        return None
    item = next((i for i in matched if i.get("name") == name), None)
    if item is None:
        return None
    clean = validate_args(item.get("inputSchema") or {}, args)
    if clean is None:
        return None
    return name, clean
