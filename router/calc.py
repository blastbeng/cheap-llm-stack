"""Arithmetic over evidence: the model reads, Python computes.

A 1.7B reads "il doppio è la lunghezza della gemella" and "il corridoio è lungo
quanto la gemella" correctly and then answers by quoting both snippets: the
comprehension is fine, the multiplication is what it cannot do. This is the one
grounded case (`multihop` in `scripts/factcheck.py`) that stayed red after every
prompt fix, because the missing part was never language.

So the quantity is not guessed: it enters the evidence ledger as a record
(`calculation result: 256`) that the synthesis turn can cite, exactly like a
tool result. Two ways to get the expression, both checked against the evidence:

  * `relation_expr` -- when the evidence states the relation in words this module
    knows (`il doppio`, `la metà`, `il triplo`, `il quadruplo`, `N volte`,
    a percentage), and there is exactly one such record with exactly one number
    in it, the expression is derived deterministically: no model call;
  * otherwise the caller may compile one with a small model (`compile_prompt`)
    and hand it to `item()`, which rejects anything it cannot prove.

Nothing is invented. An operand is only accepted when it appears in the evidence
or is a plain constant (a multiplier such as the 2 of "il doppio"), the grammar
is a closed whitelist over AST nodes, and the result has to be finite and sane.
A rejected expression costs one log line, never a wrong number in an answer.
"""

from __future__ import annotations

import ast
import math
import os
import re

ENABLED = os.environ.get("ROUTER_CALC", "1") == "1"
MODEL = os.environ.get("ROUTER_CALC_MODEL", "chat")

MAX_EXPR_CHARS = 80
MAX_RESULT = 1e12
MAX_POWER = 12
# A literal the evidence does not have to contain: a multiplier ("128*2"), a
# percentage base ("100-20"). Wider than this and it is a data point, not a
# constant, and it has to be found in the evidence.
CONST_MAX = 100

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_EXPR_OK = re.compile(r"^[0-9.,+\-*/%() ]+$")
_OPERATOR = re.compile(r"[+\-*/%]")
_ID = re.compile(r"^\[S\d+\]\s*", re.M)

# Relation words this module can turn into an expression without a model.
RELATIONS = (
    (re.compile(r"\bil doppio\b", re.I), "*2"),
    (re.compile(r"\bla met\S*\b", re.I), "/2"),
    (re.compile(r"\bil triplo\b", re.I), "*3"),
    (re.compile(r"\bil quadruplo\b", re.I), "*4"),
)
TIMES = re.compile(r"\b(\d{1,3})\s+volte\b", re.I)
PERCENT = re.compile(r"\b(?:sconto|ribasso|scontato)\D{0,12}(\d{1,3})\s*%", re.I)

# A question that is nothing but a literal operation ("quanto fa 12 per 12?")
# is not a fact to recall and not evidence to read: it is arithmetic on the
# question itself. The fast tier read Italian "per" as division -- measured on
# the board, 8 Dec 2026: `quanto fa 12 per 12?` -> `12 diviso 12 = 1` and
# `quanto fa 27 per 3?` -> `27 diviso 3 = 9`, both confident. The operation is
# computed here in 0 ms instead, like the clock: a machine state, not a guess.
_PLAIN_CUE = re.compile(
    r"(?:quanto\s+(?:fa|fanno|vale)|quant'?[eè]|calcola(?:mi|te)?|calcoliamo|"
    r"what\s+is|what's|how\s+much\s+is|calculate)\s+",
    re.I,
)
_PLAIN_TAIL = re.compile(r"[\s?.!=]+$")
# What may sit before the cue without changing the question: punctuation and a
# greeting. Anything else is another sentence (see `plain`).
_PLAIN_LEAD = re.compile(
    r"^[\s,:.!?\-]*(?:ciao|hey|hi|hello|buongiorno|buonasera|buon pomeriggio|"
    r"salve|ehi|ok|allora|senti|per\s+favore|please|grazie|thanks|"
    r"scusa|scusi)\s*[\s,:.!?\-]*$",
    re.I,
)
# The words a question uses instead of symbols. "diviso per" first: "per" alone
# is a multiplication, and the division is the phrase that contains it.
_PLAIN_WORDS = (
    (re.compile(r"\bdiviso\s+(?:per|da)\b", re.I), "/"),
    (re.compile(r"\bdiviso\b|\bfratto\b", re.I), "/"),
    (re.compile(r"\bper\b", re.I), "*"),
    (re.compile(r"\bpiù\b|\bpiu\b|\bplus\b", re.I), "+"),
    (re.compile(r"\bmeno\b|\bminus\b", re.I), "-"),
)
_PLAIN_X = re.compile(r"(?<=\d)\s*[x×·]\s*(?=\d)", re.I)
_PLAIN_DIV = re.compile(r"(?<=\d)\s*÷\s*(?=\d)")

ARG_SYSTEM = (
    "You are an arithmetic compiler. The question asks for a quantity and the "
    "context states the numbers it comes from. Reply ONLY with a JSON object, "
    "no text and no markdown, shaped as {\"expr\": \"<expression>\"}. The "
    "expression uses ONLY numbers that appear in the context, plus a plain "
    "multiplier when the context states the relation in words (the 2 of "
    "\"il doppio\"). Use * / + - and parentheses. Never write the result: write "
    "the operation. If the context does not determine the quantity by "
    "arithmetic, reply {\"expr\": \"\"}."
)


def _norm(token: str) -> str:
    """A number token as digits, so `1.224`, `1224` and `1 224` compare equal."""
    token = token.strip()
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", token):
        return token.replace(".", "")
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+", token):
        return token.replace(",", "")
    if "," in token and "." not in token:
        return token.replace(",", ".")
    return token


def _literal(token: str) -> str:
    """The same token as a Python literal (`1.224` is one thousand two hundred)."""
    return _norm(token)


def bodies(evidence: str) -> list[str]:
    """The ledger lines without their `[S#]` ids (an id is not a number)."""
    out = []
    for line in (evidence or "").splitlines():
        line = _ID.sub("", line).strip()
        if line:
            out.append(line)
    return out


def _numbers(evidence: str) -> list[str]:
    """Distinct numbers in the evidence, in order of appearance."""
    found = []
    for token in NUMBER.findall(evidence or ""):
        item = _norm(token)
        if item not in found:
            found.append(item)
    return found


def allowed(evidence: str) -> set[str]:
    values = {_norm(str(i)) for i in range(CONST_MAX + 1)}
    values.update(_numbers(evidence))
    return values


def check(expr: str, evidence: str) -> str | None:
    """The reason this expression cannot be trusted as evidence, or None."""
    expr = (expr or "").strip().strip("\"'`")
    if not expr:
        return "empty expression"
    if len(expr) > MAX_EXPR_CHARS:
        return "expression too long"
    if not _EXPR_OK.match(expr):
        return "outside the arithmetic grammar"
    if not _OPERATOR.search(expr):
        return "not an operation: a bare number is not computed"
    known = allowed(evidence)
    for token in NUMBER.findall(expr):
        if _norm(token) not in known:
            return "operand %s is not in the evidence" % token
    return None


def value(expr: str):
    """Evaluate the expression with a closed whitelist of AST nodes."""
    source = NUMBER.sub(lambda m: _literal(m.group(0)), expr or "")
    tree = ast.parse(source, mode="eval")
    return _eval(tree.body)


def _eval(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _eval(node.operand)
        return -inner if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.BinOp):
        left, right = _eval(node.left), _eval(node.right)
        op = node.op
        if isinstance(op, ast.Add):
            return left + right
        if isinstance(op, ast.Sub):
            return left - right
        if isinstance(op, ast.Mult):
            return left * right
        if isinstance(op, ast.Div):
            if right == 0:
                raise ValueError("division by zero")
            return left / right
        if isinstance(op, ast.Mod):
            if right == 0:
                raise ValueError("modulo by zero")
            return math.fmod(left, right)
        if isinstance(op, ast.Pow):
            if abs(right) > MAX_POWER:
                raise ValueError("exponent too large")
            return left ** right
    raise ValueError("unsupported operator")


def render(number: float) -> str:
    if abs(number - round(number)) < 1e-9:
        return str(int(round(number)))
    return ("%.4f" % number).rstrip("0").rstrip(".")


def item(expr: str, evidence: str, source: str = "") -> dict | None:
    """The `[S#]` record for this expression, or None when it does not hold."""
    problem = check(expr, evidence)
    if problem:
        return None
    try:
        number = value(expr)
    except (SyntaxError, ValueError, TypeError, OverflowError):
        return None
    if not math.isfinite(number) or abs(number) > MAX_RESULT:
        return None
    return {"text": "calculation result: " + render(number), "source": source}


def relation_expr(evidence: str) -> str | None:
    """The expression a lone relation sentence states, if it is unambiguous.

    `La galleria è lunga 128 metri; il doppio è la lunghezza della gemella` ->
    `128*2`. None when no relation is stated, when two records state one (which
    is the question the model's own reading has to settle), or when a record has
    more than one number (which is ambiguous about the base).
    """
    candidates = []
    for body in bodies(evidence):
        factor = None
        percent = None
        times = None
        for pattern, suffix in RELATIONS:
            if pattern.search(body):
                factor = suffix
                break
        if not factor:
            times = TIMES.search(body)
            if times:
                factor = "*" + times.group(1)
        if not factor:
            percent = PERCENT.search(body)
            if percent:
                discount = int(percent.group(1))
                factor = "*(100-%d)/100" % discount
        if not factor:
            continue
        numbers = _numbers(body)
        # "Sconto del 20% su 250 euro" / "3 volte 45 metri": the rate and the
        # multiplier are the operator, the other number is the base.
        if percent is not None:
            numbers = [n for n in numbers if n != _norm(percent.group(1))]
        if times is not None:
            numbers = [n for n in numbers if n != _norm(times.group(1))]
        if len(numbers) != 1:
            continue
        candidates.append(numbers[0] + factor)
    if len(candidates) != 1:
        return None
    return candidates[0]


def expr_from(text: str) -> str:
    """The expression out of a compiler reply (JSON preferred, bare tolerated)."""
    text = (text or "").strip()
    if not text:
        return ""
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        import json
        try:
            payload = json.loads(text[start:end + 1])
        except Exception:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("expr"), str):
            return payload["expr"].strip()
    line = text.splitlines()[0]
    return line.strip().strip("\"'`")


def compile_prompt(question: str, evidence: str, limit: int = 2000) -> list[dict]:
    return [
        {"role": "system", "content": ARG_SYSTEM},
        {"role": "user", "content": "Context:\n%s\n\nQuestion:\n%s\n\nReply with the "
                                    "JSON only." % ((evidence or "").strip()[:limit],
                                                    (question or "").strip())},
    ]


def plain(question: str) -> str | None:
    """The answer to a question that is nothing but a literal operation.

    `quanto fa 12 per 12?` -> `12 × 12 = 144`. None for anything else: a
    schedule ("a che ora chiude il negozio?"), a rate, a document to read, a
    bare number with no operator, or a question whose arithmetic the evidence
    has to prove. Two guards keep it from guessing at an ambiguous message:

      * a cue word ("quanto fa", "calcola", "what is") or a word operator
        ("per", "diviso", "più", "meno") has to be there, so a bare `12/12`
        stays a message and not a division;
      * the whole remaining text has to be the expression, so `quanto fa 12 per
        12 euro di sconto?` keeps its own route.

    Division by zero and anything the grammar rejects return None: the turn
    then takes its ordinary path, and no number is invented.
    """
    if not ENABLED or not isinstance(question, str):
        return None
    text = " ".join(question.strip().split())
    if not text or len(text) > MAX_EXPR_CHARS:
        return None
    # The cue may follow a greeting ("ciao, quanto fa 12 per 12?"), because a
    # greeting does not change what is asked. A cue inside a longer sentence
    # does ("prima dimmi che giorno è, poi calcola 12 per 12" asks two things),
    # so only an empty or greeting-only prefix is allowed.
    match = _PLAIN_CUE.search(text)
    if match is None:
        cued = False
    elif match.start() == 0:
        cued = True
    elif _PLAIN_LEAD.match(text[:match.start()]):
        text = text[match.start():]
        cued = True
    else:
        return None
    text = _PLAIN_CUE.sub("", text)
    text = _PLAIN_TAIL.sub("", text)
    spoken = any(pattern.search(text) for pattern, _ in _PLAIN_WORDS)
    if not cued and not spoken:
        return None
    text = _PLAIN_X.sub("*", text)
    text = _PLAIN_DIV.sub("/", text)
    for pattern, op in _PLAIN_WORDS:
        text = pattern.sub(op, text)
    text = text.replace(",", ".")
    text = " ".join(text.split())
    if not _EXPR_OK.match(text) or not _OPERATOR.search(text):
        return None
    if len(NUMBER.findall(text)) < 2:
        return None
    try:
        number = value(text)
    except (SyntaxError, ValueError, TypeError, OverflowError):
        return None
    if not math.isfinite(number) or abs(number) > MAX_RESULT:
        return None
    pretty = re.sub(r"\s*([-+*/%])\s*", r" \1 ", text)
    pretty = pretty.replace("*", "×").replace("/", "÷")
    return "%s = %s" % (pretty.strip(), render(number))
