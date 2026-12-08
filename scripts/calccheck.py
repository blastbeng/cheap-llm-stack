#!/usr/bin/env python3
"""Battery for arithmetic over evidence (`router/calc.py`).

The case this exists for, measured on the board, is `multihop` in
`factcheck.py`: two snippets, "la galleria è lunga 128 metri; il doppio è la
lunghezza della gemella" and "il corridoio è lungo quanto la gemella", and a
question that asks for the corridor's length. Every model of this size reads
both correctly, quotes both, and never multiplies — the failure is arithmetic,
not comprehension, and no prompt fixed it. So the product is computed in Python
and enters the ledger as evidence the answer can cite.

What this battery pins is the other half of that deal: the router must never
compute a number the evidence does not prove. An expression with an invented
operand, a bare result the model made up, an unsupported operator or an
ambiguous pair of relations is rejected, and the turn falls back to the ordinary
grounded answer.

Pure functions, no network, no models:

    python3 scripts/calccheck.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "router"))

import calc as C  # noqa: E402
import grounding as G  # noqa: E402

# The exact `multihop` payload from factcheck.py, as the ledger renders it.
MULTIHOP = (
    "[S1] La galleria naturale del Monte è lunga 128 metri; il doppio è la "
    "lunghezza della galleria artificiale gemella.\n"
    "[S2] Il corridoio è lungo quanto la galleria artificiale gemella del Monte."
)

CASES = []


def case(fn):
    CASES.append(fn)
    return fn


@case
def the_multihop_evidence_yields_the_product():
    expr = C.relation_expr(MULTIHOP)
    assert expr == "128*2", expr
    item = C.item(expr, MULTIHOP)
    assert item and item["text"] == "calculation result: 256", item


@case
def a_bare_number_is_never_a_computation():
    # The model's own answer ("256") has no operand in the evidence: it could
    # only have come from mental arithmetic, which is the failure being fixed.
    assert C.item("256", MULTIHOP) is None
    assert "not an operation" in (C.check("256", MULTIHOP) or "")


@case
def an_operand_must_appear_in_the_evidence():
    assert C.item("128*2", MULTIHOP)["text"].endswith("256")
    assert C.item("130*2", MULTIHOP) is None
    assert "not in the evidence" in (C.check("130*2", MULTIHOP) or "")


@case
def a_thousand_separator_is_one_number():
    # Italian writes 1224 as "1.224" and copies it that way into an expression.
    evidence = "[S1] Il paese si trova a 1.224 metri sul livello del mare."
    assert C.item("1.224*2", evidence)["text"].endswith("2448")
    assert C.item("1224*2", evidence)["text"].endswith("2448")


@case
def a_percentage_rate_is_the_operator_not_the_base():
    evidence = "[S1] Sconto del 20% sul prezzo di 250 euro."
    expr = C.relation_expr(evidence)
    assert expr == "250*(100-20)/100", expr
    assert C.item(expr, evidence)["text"].endswith("200")


@case
def times_says_the_multiplier_and_the_base():
    evidence = "[S1] Il ponte è 3 volte i 45 metri del tratto principale."
    expr = C.relation_expr(evidence)
    assert expr == "45*3", expr
    assert C.item(expr, evidence)["text"].endswith("135")


@case
def a_half_is_a_division():
    evidence = "[S1] La torre è la metà dei 90 metri del campanile."
    expr = C.relation_expr(evidence)
    assert expr == "90/2", expr
    assert C.item(expr, evidence)["text"].endswith("45")


@case
def two_relations_are_left_to_the_answer_turn():
    # Two records state a relation: which one answers the question is a reading,
    # not arithmetic, so the deterministic path abstains.
    evidence = ("[S1] A è 10 metri, il doppio di B.\n"
                "[S2] C è 4 metri, il triplo di D.")
    assert C.relation_expr(evidence) is None


@case
def one_relation_over_two_numbers_abstains():
    evidence = "[S1] Il ponte è lungo 128 metri e il doppio dei 30 metri del vicino."
    assert C.relation_expr(evidence) is None


@case
def the_grammar_is_closed():
    for expr in ("2**999", "128/0", "__import__('os')", "128*2; x", "128*2 # note"):
        assert C.item(expr, MULTIHOP) is None, expr
    assert C.value("(128+2)*2") == 260.0


@case
def a_lone_number_is_not_evidence_of_a_relation():
    # No relation word: nothing to compute, the ordinary grounded answer runs.
    evidence = "[S1] Il corridoio è lungo 128 metri."
    assert C.relation_expr(evidence) is None


@case
def the_compiler_is_asked_for_the_operation():
    assert "Never write the result" in C.ARG_SYSTEM
    prompt = C.compile_prompt("quanto è lungo?", MULTIHOP)
    assert prompt[0]["role"] == "system" and prompt[1]["role"] == "user"
    assert MULTIHOP[:60] in prompt[1]["content"]
    assert C.expr_from('{"expr": "128*2"}') == "128*2"
    assert C.expr_from("128*2") == "128*2"
    assert C.expr_from('{"expr": ""}') == ""


@case
def a_computed_number_is_a_citable_record():
    # What the synthesis turn receives: the ledger item keeps the same shape a
    # tool result gets, so verification can tie the claim to it.
    item = C.item("128*2", MULTIHOP)
    items = [{"id": "S1", "text": "La galleria è lunga 128 metri.", "source": ""},
             dict(item, id="S2")]
    block = G.evidence_block(items)
    assert "[S2] calculation result: 256" in block, block
    assert "256" in G._numbers(block), "the verifier cannot see the number"


@case
def a_literal_operation_is_answered_here_not_by_the_model():
    # Measured on the board, 8 Dec 2026: the fast tier read Italian "per" as
    # division — `quanto fa 12 per 12?` answered `12 diviso 12 = 1`,
    # `quanto fa 27 per 3?` answered 9. The operation is computed instead.
    for question, expected in (
            ("quanto fa 12 per 12?", "12 × 12 = 144"),
            ("Quanto fa 27 per 3?", "27 × 3 = 81"),
            ("quanto fa 12 * 12?", "12 × 12 = 144"),
            ("quanto fa 12 x 12?", "12 × 12 = 144"),
            ("quanto fa 12 + 12?", "12 + 12 = 24"),
            ("quanto fa 100 meno 42?", "100 - 42 = 58"),
            ("quanto fa 12 diviso 4?", "12 ÷ 4 = 3"),
            ("quanto fa 12 diviso per 4?", "12 ÷ 4 = 3"),
            ("quanto fa 12,5 per 4?", "12.5 × 4 = 50"),
            ("quanto fa 2 + 3 * 4?", "2 + 3 × 4 = 14"),
            ("che ore sono? no: quant'è 12 per 12", None),
            ("what is 12 x 12?", "12 × 12 = 144"),
            ("calcola 7 per 6", "7 × 6 = 42"),
            ("12 per 12", "12 × 12 = 144"),
            ("ciao, quanto fa 12 per 12?", "12 × 12 = 144"),
            ("ok. calcola 7 per 6", "7 × 6 = 42"),):
        got = C.plain(question)
        assert got == expected, "%r -> %r (wanted %r)" % (question, got, expected)


@case
def a_message_that_is_not_only_an_operation_keeps_its_route():
    for question in (
            "quanto fa 12 per 12 euro di sconto?",
            "quanto costa 12 per 12?",
            "a che ora chiude il negozio?",
            "12/12",                     # a date or a score, not a division
            "12",                        # a bare number is not an operation
            "che giorno è oggi?",
            "scrivi 12 per 12 in python",
            "12 diviso 0",               # division by zero is not answered
            "quanto fa (12+3 per 2",     # an unbalanced parenthesis
            "spiega perché 12 per 12 fa 144",
            "mi sai dire quanto fa 12 per 12?",          # a cue inside a sentence
            "prima dimmi che giorno è, poi calcola 12 per 12",
            "grazie! 12 per 12",                         # no cue, only a greeting
            ""):
        got = C.plain(question)
        assert got is None, "%r -> %r" % (question, got)


@case
def a_tool_loop_in_flight_is_not_hijacked_by_arithmetic():
    # The router only consults `plain` when no tool history and no image are in
    # the turn (see the call site); here: the recogniser still refuses a turn
    # whose text is not only the operation, which is what a synthesis prompt
    # looks like.
    assert C.plain("Quanto è lungo il corridoio, in metri? Rispondi solo con il numero.") is None


def main() -> int:
    failed = 0
    for fn in CASES:
        try:
            fn()
            print("%-56s PASS" % fn.__name__)
        except AssertionError as exc:
            failed += 1
            print("%-56s FAIL  %s" % (fn.__name__, exc))
    print("\n%d/%d passed" % (len(CASES) - failed, len(CASES)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
