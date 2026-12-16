#!/usr/bin/env python3
"""
configcheck.py - the llama-swap routing groups must describe what the board can
actually hold.

This is offline and dependency-free: config.yaml is read as text with the same
indentation rules llama-swap uses, so it runs on a fresh checkout with no
PyYAML and no board. It checks the three properties that keep an on-demand tier
from becoming a swap storm on a 12 GB machine:

  * a model belongs to at most one group (upstream refuses duplicates, but this
    is a hand-written file and the failure should be a second, not a boot);
  * a model with `ttl: 0` (meant to stay resident) sits in a group that is
    `persistent: true`, so another group can never evict it;
  * the two heavy on-demand tiers - `deep` and `vision` - share one group with
    `swap: true`, so loading one evicts the other;
  * the systemd unit keeps `ROUTER_DEEP_TIER=0`: with the 16k windows the
    resident core set is a measured 8.6 GB and the 4B tier does not fit beside
    it (measured 7 Dec 2026: zram 100 %, earlyoom SIGTERMed deep);
  * config.yaml and README document that measured 8.6 GB committed set, not the
    3.8 GB of GGUF files — the figure that made `deep` look affordable.

The `deep_and_vision_swap_each_other` case is the regression. Measured on the
board, 6 Dec 2026: `deep` sat
in llama-swap's implicit `(default)` group, which is `exclusive: true`, and
`heavy` was `exclusive: false`. Loading `deep` evicted `vision`, but loading
`vision` did NOT evict `deep`, so the two could be resident together: 4.4 GB
core + 3.2 GB deep + 2.4 GB vision. zram hit 100 %, MemAvailable fell to
120 MB and the board stopped answering SSH for ~20 minutes until llama-swap was
stopped. A shared `swap: true` group makes the eviction symmetric.

Usage:
  scripts/configcheck.py
  scripts/configcheck.py -v      # print every case, not only the failures

Exit code 0 when every case passes.
"""

from __future__ import annotations

import os
import re
import sys

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.yaml")
UNIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "systemd",
                    "llm-router.service")
README = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "README.md")
INSTALL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "install.sh")
ROUTER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "router",
                      "llm_router.py")


def _strip_comment(line: str) -> str:
    """Drop a trailing comment. config.yaml never has '#' inside a value."""
    return line.split("#", 1)[0].rstrip()


def parse(text: str) -> tuple[dict, dict]:
    """Return (models, groups) from the two top-level sections we need.

    models: {id: {"ttl": int|None}}
    groups: {id: {"swap": bool, "exclusive": bool, "persistent": bool,
                  "members": [id]}}
    """
    models: dict[str, dict] = {}
    groups: dict[str, dict] = {}
    section = None
    group = None
    member_indent = None

    for raw in text.splitlines():
        line = _strip_comment(raw)
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        body = line.strip()

        if indent == 0:
            section = body[:-1] if body.endswith(":") else None
            group = None
            member_indent = None
            continue
        if section not in ("models", "routing"):
            continue

        if section == "models":
            if indent == 2 and body.endswith(":"):
                models[body[:-1].strip()] = {"ttl": None}
            elif indent == 4 and ":" in body:
                key, value = body.split(":", 1)
                if key.strip() == "ttl":
                    try:
                        models[list(models)[-1]]["ttl"] = int(value.strip())
                    except (ValueError, IndexError):
                        pass
            continue

        # routing:  groups: is at indent 6, a group id at indent 8,
        # its keys at indent 10, members at indent 12 ("- id").
        if body == "groups:":
            continue
        if indent == 8 and body.endswith(":"):
            group = body[:-1].strip()
            groups[group] = {"swap": False, "exclusive": True,
                             "persistent": False, "members": []}
            member_indent = None
            continue
        if group is None:
            continue
        if indent == 10 and ":" in body:
            key, value = body.split(":", 1)
            key, value = key.strip(), value.strip().lower()
            if key == "members":
                member_indent = 12 if not value else None
            elif key in ("swap", "exclusive", "persistent"):
                groups[group][key] = value == "true"
            continue
        if body.startswith("- ") and member_indent is not None \
                and indent >= member_indent:
            groups[group]["members"].append(body[2:].strip())

    return models, groups


def model_block(text: str, model: str) -> str:
    """The raw text of one `models:` entry, from its id to the next id."""
    start = re.search(r"^  %s:\s*$" % re.escape(model), text, re.M)
    assert start, "config.yaml has no model %r" % model
    rest = text[start.end():]
    end = re.search(r"^  \S+:\s*$", rest, re.M)
    return rest[:end.start()] if end else rest


def expand_macros(block: str, text: str) -> str:
    """Replace ${name} with the macros: entry that defines it."""
    macros = dict(re.findall(r"^  ([a-z_]+):\s+(\S[^\n]*)$", text, re.M))
    return re.sub(r"\$\{([a-z_]+)\}",
                  lambda m: macros.get(m.group(1), m.group(0)), block)


def group_of(groups: dict, model: str) -> str | None:
    for gid, cfg in groups.items():
        if model in cfg["members"]:
            return gid
    return None


def cases(models: dict, groups: dict):
    def no_duplicate_membership():
        owners: dict[str, list[str]] = {}
        for gid, cfg in groups.items():
            for m in cfg["members"]:
                owners.setdefault(m, []).append(gid)
        dupes = {m: g for m, g in owners.items() if len(g) > 1}
        assert not dupes, "model in several groups: %r" % dupes

    def resident_models_are_persistent():
        for model, cfg in models.items():
            if cfg["ttl"] != 0:
                continue
            gid = group_of(groups, model)
            assert gid is not None, "%s has ttl: 0 but no group" % model
            assert groups[gid]["persistent"], (
                "%s is meant to stay resident (ttl: 0) but group %r is not "
                "persistent" % (model, gid))

    def heavy_tiers_share_a_swapping_group():
        # The evictable pair is now the fast 2B `chat` and the on-demand VLM:
        # core (4B 5.5 + embedding 1.4) + chat 2.5 + vision 2.4 does not fit in
        # 12 GB, so one must evict the other. `chat` has ttl 900, not 0: it is
        # not a persistent member and must not claim to be one.
        for model in ("chat", "vision"):
            assert model in models, "%s is missing from models" % model
            assert models[model]["ttl"] != 0, (
                "%s must unload on its own (ttl: 0 makes it resident)" % model)
        chat, vision = group_of(groups, "chat"), group_of(groups, "vision")
        assert chat is not None, (
            "chat is in no explicit group: llama-swap then puts it in the "
            "implicit (default) group, which vision's group cannot evict")
        assert vision is not None, "vision is in no group"
        assert chat == vision, (
            "chat is in %r and vision in %r: loading one would not evict the "
            "other, and the pair does not fit in 12 GB" % (chat, vision))
        assert groups[chat]["swap"], (
            "group %r holds chat+vision but swap: false, so they can be "
            "resident together" % chat)

    def persistent_members_never_ttl_out():
        # A group's `persistent: true` stops OTHER groups from evicting a
        # member; it does not stop the member's own `ttl` (llama-swap
        # config-schema). Measured 7 Dec 2026: `extract` sat in core/persistent
        # with `ttl: 600` and the journal showed `<extract> Unloading model, TTL
        # of 600s reached` every ten idle minutes — the warm loop loaded it at
        # boot only to have it evicted, and the first extraction after that paid
        # 2.6 s against 1.2 s warm.
        for gid, cfg in groups.items():
            if not cfg["persistent"]:
                continue
            for model in cfg["members"]:
                ttl = models.get(model, {}).get("ttl")
                assert ttl == 0, (
                    "%s is a member of persistent group %r but has ttl %r: it "
                    "still unloads on its own" % (model, gid, ttl))

    def core_is_persistent_and_not_swapping():
        gid = group_of(groups, "embedding-model")
        assert gid is not None, "embedding-model has no group"
        assert groups[gid]["persistent"], "the embedding model's group must be persistent"
        assert not groups[gid]["swap"], "the embedding model's group must keep all members loaded"

    def installer_downloads_what_config_names():
        # The 9 Dec 2026 two-tier rewrite changed the ids in config.yaml and left
        # install.sh describing the five-model stack it replaced: a fresh install
        # would download six files the config never opens, and `--prune-models`
        # would have deleted both live text tiers. The installer's list is a
        # second copy of the same truth, so it is compared here instead of
        # trusted (the prune whitelist itself is read back from config.yaml).
        with open(CONFIG, encoding="utf-8") as fh:
            wanted = set(re.findall(r"\$\{models_dir\}/(\S+\.gguf)", fh.read()))
        with open(INSTALL, encoding="utf-8") as fh:
            block = re.search(r"^REQUIRED_MODELS=\((.*?)^\)",
                              fh.read(), re.S | re.M)
        assert block, "install.sh has no REQUIRED_MODELS array"
        listed = set(re.findall(r'"([^"]+\.gguf)"', block.group(1)))
        assert wanted, "config.yaml names no .gguf file"
        assert listed == wanted, (
            "install.sh downloads %r but config.yaml opens %r"
            % (sorted(listed - wanted), sorted(wanted - listed)))

    def warm_list_names_served_models():
        # The warm loop's entries are llama-swap ids: a route name there is a 404
        # at every restart. Measured on the board, 16 Dec 2026, after the 9 Dec
        # rewrite: `warn: warm rag failed after 0.0s: HTTP Error 404`, twice per
        # boot, for a tier that had not existed for a week.
        with open(ROUTER, encoding="utf-8") as fh:
            found = re.search(r"^WARM_MODELS = \(([^)]*)\)", fh.read(), re.M)
        assert found, "llm_router.py has no WARM_MODELS tuple"
        warm = re.findall(r'"([^"]+)"', found.group(1))
        assert warm, "WARM_MODELS is empty"
        unknown = [m for m in warm if m not in models]
        assert not unknown, (
            "WARM_MODELS names %r, which config.yaml does not serve" % unknown)

    def unit_does_not_load_a_tier_that_cannot_fit():
        # Measured on the board, 7 Dec 2026: with the 16k windows the resident
        # core set is 8.6 GB committed and the 4B `deep` tier reached 3.6 GB.
        # Loading it drove zram to 100 % (MemAvailable 422 MB) and earlyoom
        # SIGTERMed deep. The unit must keep it off until >=2 GB are freed.
        with open(UNIT, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        enabled = [ln.strip() for ln in lines
                   if ln.strip().startswith("Environment=ROUTER_DEEP_TIER=")
                   and ln.strip() != "Environment=ROUTER_DEEP_TIER=0"]
        assert not enabled, (
            "systemd enables the deep tier, but core+deep does not fit in 12 GB: %r"
            % enabled)

    def documented_resident_set_is_committed():
        # Measured on the board, 7 Dec 2026: 3.8 GB is the five GGUF files; the
        # *committed* core set (RSS+swap) at the 16 k windows is 8.6 GB. The old
        # 3.8 GB figure is how `deep` (3.6 GB) got treated as affordable and
        # drove zram to 100 %, so neither file may present the GGUF size as the
        # resident set again.
        texts = {}
        for path in (CONFIG, README):
            with open(path, encoding="utf-8") as fh:
                texts[path] = fh.read()
        for path, text in texts.items():
            for line in text.splitlines():
                low = line.lower()
                if "resident" not in low or "3.8 gb" not in low:
                    continue
                assert ("gguf" in low or "files" in low or "wrong" in low), (
                    "%s still presents the 3.8 GB of GGUF files as the resident "
                    "set: %r" % (os.path.basename(path), line.strip()))
        row = [ln for ln in texts[README].splitlines()
               if ln.startswith("| resident set |")]
        assert row, "README has no `resident set` row in the measured table"
        # The measured figure moves when a model changes; the check is that the
        # README row and the config rules name the SAME one, so a resident-set
        # number cannot be updated in one file and left stale in the other.
        figures = re.findall(r"(\d+\.\d+) GB", row[0])
        assert figures and ("RSS" in row[0] or "committed" in row[0]), (
            "README resident-set row must carry the measured committed figure: %r"
            % row[0])
        assert figures[0] in texts[CONFIG], (
            "config design rules do not carry the %s GB committed figure the README "
            "documents" % figures[0])

    def prompt_cache_is_bounded():
        # llama-server's prompt cache defaults to 8192 MiB and, on a hybrid
        # model, it is filled by context checkpoints of ~55 MiB each that count
        # against it (upstream: ggml-org/llama.cpp#31392, maintainer answer of
        # 5 Dec 2026). Measured on the board, 16 Dec 2026: the 4B tier's
        # committed set (RSS+swap) reached 8.1 GB - 4.7 GB resident and 3.4 GB
        # in zram, MemAvailable 1.7 GB, the healthcheck's "swap 99 % used"
        # warning - against the 5.5 GB documented on 9 Dec, growing ~110 MiB
        # (two checkpoints) per completed turn and never releasing it. One
        # unbounded cache per tier is also one per *process*: every model in
        # this file may ask for 8 GiB on a board that has 12. The fix lives in
        # one macro, so the check is that the macro stays a bound and that no
        # model command quietly drops the reference to it.
        with open(CONFIG, encoding="utf-8") as fh:
            text = fh.read()
        macro = re.search(r"^  cache_args:\s*--cache-ram\s+(-?\d+)\s*$", text, re.M)
        assert macro, ("config.yaml has no `cache_args: --cache-ram N` macro: "
                       "every tier would run with the 8192 MiB default")
        value = int(macro.group(1))
        assert 0 < value <= 2048, (
            "cache_args bounds the prompt cache at %d MiB; it must be a bound "
            "(1..2048), not the 8 GiB default and not -1" % value)
        for model in models:
            cmd = expand_macros(model_block(text, model), text)
            found = re.search(r"--cache-ram\s+(-?\d+)", cmd)
            assert found, (
                "model %r runs without --cache-ram: its prompt cache would be "
                "the 8192 MiB default" % model)
            assert 0 < int(found.group(1)) <= 2048, (
                "model %r bounds its prompt cache at %s MiB" % (model, found.group(1)))

    return [
        ("model_in_at_most_one_group", no_duplicate_membership, ""),
        ("resident_models_are_persistent", resident_models_are_persistent, ""),
        ("persistent_members_never_ttl_out", persistent_members_never_ttl_out, ""),
        ("chat_and_vision_swap_each_other", heavy_tiers_share_a_swapping_group, ""),
        ("embedding_group_is_persistent", core_is_persistent_and_not_swapping, ""),
        ("installer_downloads_what_config_names", installer_downloads_what_config_names, ""),
        ("warm_list_names_served_models", warm_list_names_served_models, ""),
        ("prompt_cache_is_bounded", prompt_cache_is_bounded, ""),
        ("deep_tier_stays_off", unit_does_not_load_a_tier_that_cannot_fit, ""),
        ("documented_resident_set_is_committed",
         documented_resident_set_is_committed, ""),
    ]


def main() -> int:
    verbose = "-v" in sys.argv or "--verbose" in sys.argv
    with open(CONFIG, encoding="utf-8") as fh:
        models, groups = parse(fh.read())
    if not models or not groups:
        print("FAIL  could not parse models/groups from %s" % CONFIG)
        return 1

    failures = 0
    checks = cases(models, groups)
    for name, func, note in checks:
        try:
            func()
            if verbose:
                print("%-38s PASS %s" % (name, note))
        except AssertionError as exc:
            failures += 1
            print("%-38s FAIL %s" % (name, exc))
    print("RESULT %d/%d config cases" % (len(checks) - failures, len(checks)))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
