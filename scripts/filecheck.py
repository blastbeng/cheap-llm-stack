#!/usr/bin/env python3
"""Battery for the shared-filesystem contract (router/files.py).

An attachment in a chat client lives at a container path
(`/app/backend/data/uploads/<id>_<name>`) that no MCP server can open. The
contract maps it to the shared mount (`/tmp/openwebui-uploads/<name>`) and
stages produced files under `/tmp/llm-*`. This battery is pure unit tests, so
it runs anywhere:

    python3 scripts/filecheck.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "router"))

import files as F  # noqa: E402

CASES = []


def case(fn):
    CASES.append(fn)
    return fn


@case
def openwebui_upload_is_mapped():
    src = "/app/backend/data/uploads/5571414f-983f-464a-8fca-ca1862eaf2df_generated-image.jpg"
    want = "/tmp/openwebui-uploads/5571414f-983f-464a-8fca-ca1862eaf2df_generated-image.jpg"
    assert F.map_path(src) == want, F.map_path(src)
    assert F.is_shared(want)


@case
def openwebui_data_is_mapped():
    assert F.map_path("/app/backend/data/uploads") == "/tmp/openwebui-uploads"
    assert (F.map_path("/app/backend/data/webui.db")
            == "/opt/docker/compose/openwebui/data/webui.db")


@case
def file_scheme_and_traversal():
    assert F.map_path("file:///app/backend/data/uploads/x.png") == \
        "/tmp/openwebui-uploads/x.png"
    assert F.map_path("/tmp/a/../b.png") == "/tmp/a/../b.png"  # untouched value
    assert F.is_shared("/tmp/./a.png")


@case
def shared_roots():
    for path in ("/tmp/x.png", "/opt/projects/a/b.jpg", "/opt/docker/compose/x"):
        assert F.is_shared(path), path
    for path in ("/app/backend/data/x.png", "relative.png", "/home/user/a.png"):
        assert not F.is_shared(path), path


@case
def stage_target_is_flat_and_unique():
    target = F.stage_target("/app/backend/data/uploads/x.png", "img")
    assert target.startswith("/tmp/llm-"), target
    assert target.endswith("-x.png"), target
    assert F.stage_target("/a/x.png", "img") != F.stage_target("/b/x.png", "img")


@case
def stage_command_copies_and_verifies():
    target, command = F.stage_command("/opt/projects/eval/foto.jpg")
    assert target.startswith("/tmp/llm-")
    assert "cp -f" in command and target in command
    assert command.index("/opt/projects/eval/foto.jpg") < command.index(target)


@case
def rewrite_args_maps_file_paths():
    args = {"file_path": "/app/backend/data/uploads/a.png"}
    out = F.rewrite_args("read_image", args)
    assert out["file_path"] == "/tmp/openwebui-uploads/a.png", out


@case
def rewrite_args_reaches_run_tool_nested_arguments():
    args = {"name": "send_photo",
            "arguments": {"filePath": "/app/backend/data/uploads/a.png",
                          "caption": "ok"}}
    out = F.rewrite_args("mcp-tools-lite_run_tool", args)
    assert out["arguments"]["filePath"] == "/tmp/openwebui-uploads/a.png", out
    assert out["arguments"]["caption"] == "ok"


@case
def rewrite_args_leaves_queries_alone():
    args = {"query": "prezzo /app/backend/data/uploads/x.png", "count": 8}
    assert F.rewrite_args("web_search", args) == args


@case
def needs_staging_only_for_client_paths():
    assert F.needs_staging("read_image", {"file_path": "/app/x.png"}) == "/app/x.png"
    assert F.needs_staging("read_image", {"file_path": "/tmp/x.png"}) is None
    assert F.needs_staging("web_search", {"query": "x"}) is None


@case
def playwright_relative_artifact():
    assert F.map_path("../../tmp/page-2026-11-30T14-56-50-696Z.yml") == \
        "/tmp/page-2026-11-30T14-56-50-696Z.yml"
    assert F.map_path("../../tmp/console-1.log#L1") == "/tmp/console-1.log"


@case
def stage_plan_copies_private_files_only():
    staged, copies = F.stage_plan("read_image", {"file_path": "/app/backend/data/uploads/a.png"})
    # already mappable: no copy, the path is simply rewritten later
    assert copies == [], copies
    staged, copies = F.stage_plan("read_image", {"file_path": "/home/user/shot.png"})
    assert len(copies) == 1 and copies[0][0] == "/home/user/shot.png", copies
    assert staged["file_path"] == copies[0][1]
    assert staged["file_path"].startswith("/tmp/llm-")
    staged, copies = F.stage_plan("read_image", {"file_path": "/tmp/llm-x/a.png"})
    assert copies == [], copies


@case
def blurb_is_english_and_names_the_roots():
    text = F.blurb()
    assert "/tmp" in text and "/opt/projects" in text
    assert "shared" in text.lower()
    for italian in ("percorso", "file condivisi", "devi"):
        assert italian not in text.lower()


def main() -> int:
    failed = 0
    for fn in CASES:
        try:
            fn()
            print("%-46s PASS" % fn.__name__)
        except AssertionError as exc:
            failed += 1
            print("%-46s FAIL  %s" % (fn.__name__, exc))
    print("\n%d/%d passed" % (len(CASES) - failed, len(CASES)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
