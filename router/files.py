"""Shared-filesystem contract between the clients and the MCP tools.

A tool that takes a *local path* (`read_image`, `send_photo`, `send_document`,
`klaket_ingest`) runs inside its own container, and a client runs inside
another one. Only three host trees are bind-mounted at the same path
everywhere, so only they mean the same file to both sides:

    /tmp                 rw for open-terminal, playwright, chrome-devtools,
                         telegram-notify, local-image-reader, Open WebUI
    /opt/projects        rw in open-terminal and the klaket worker, ro elsewhere
    /opt/docker/compose  ro in the MCP children

Open WebUI is the client that matters here: an uploaded file is recorded as
`/app/backend/data/uploads/<id>_<name>`, a path that exists only inside the
Open WebUI container. Measured on this stack (30 Nov 2026): `read_image` on
that path answers `Error: File not found`, while the same bytes at
`/tmp/openwebui-uploads/<id>_<name>` are read correctly — because the compose
file mounts `./data/uploads` on that tmpfs directory.

So this module does two things, both deterministic:

  * `map_path()` rewrites a client-only path to the shared path of the same
    file, and `rewrite_args()` applies it to a whole tool-call argument object
    (including the nested `arguments` of the `run_tool` meta-tool);
  * `stage_command()` builds the `cp` that puts a produced file under
    `/tmp/llm-*`, which is where the *next* tool (and any client) can see it.

Staging goes to `/tmp` and not to `/tmp/openwebui-uploads`: that directory is
created by root for the Open WebUI mount and is not writable by the
open-terminal user (uid 1000), so a tool cannot copy into it.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
import re

# container prefix -> path every MCP child and the terminal can see
PREFIX_MAP = (
    ("/app/backend/data/uploads", "/tmp/openwebui-uploads"),
    ("/app/backend/data", "/opt/docker/compose/openwebui/data"),
)

# Every one of these is bind-mounted at its own path in every MCP container.
SHARED_ROOTS = ("/tmp", "/opt/projects", "/opt/docker/compose")

# Argument names that carry a filesystem path in the catalogue tools.
FILE_KEYS = ("path", "file_path", "filepath", "file", "files", "local_path",
             "output", "output_path", "destination", "src", "source_path", "dir")

# Tools whose argument is a path the *server* will open.
FILE_TOOLS = ("read_image", "send_photo", "send_document", "send_video",
              "send_audio", "klaket_ingest", "openterminal_file")

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".svg")

# /tmp/llm-<tag>-<name>: flat, world-writable directory, unique per artifact.
STAGE_PREFIX = "/tmp/llm-"


def _strip_scheme(path: str) -> str:
    if path.startswith("file://"):
        return path[7:]
    return path


def map_path(value):
    """The shared path of the same file, or the value unchanged."""
    if not isinstance(value, str):
        return value
    path = _strip_scheme(value.strip())
    # Playwright reports its artifacts relative to the workspace root
    # (`../../tmp/page-....yml#L1`); the host path is the part from /tmp on.
    anchor = path.find("#")
    if anchor > 0:
        path = path[:anchor]
    if not path.startswith("/"):
        marker = path.find("/tmp/")
        if marker >= 0 and path.startswith(("./", "../")):
            return path[marker:]
        return value
    clean = posixpath.normpath(path)
    for prefix, shared in PREFIX_MAP:
        if clean == prefix:
            return shared
        if clean.startswith(prefix + "/"):
            return shared + clean[len(prefix):]
    return value


def is_shared(path) -> bool:
    if not isinstance(path, str) or not path.startswith("/"):
        return False
    clean = posixpath.normpath(_strip_scheme(path.strip()))
    return any(clean == root or clean.startswith(root + "/") for root in SHARED_ROOTS)


def looks_like_path(value) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    return text.startswith(("/", "file://", "./", "../"))


def _basename(path: str) -> str:
    name = posixpath.basename(_strip_scheme(str(path)).rstrip("/")) or "file"
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:64]
    return name or "file"


def stage_target(path, tag: str = "file", ext: str = "") -> str:
    """`/tmp/llm-<tag>-<name>`: where a produced file must be copied to."""
    name = _basename(path)
    if ext and not name.lower().endswith(ext):
        name += ext
    digest = hashlib.sha1(("%s|%s" % (path, tag)).encode()).hexdigest()[:8]
    return "%s%s-%s" % (STAGE_PREFIX, digest, name)


def stage_command(path, tag: str = "file") -> tuple[str, str]:
    """(target, shell command) that copies `path` into the shared /tmp."""
    target = stage_target(path, tag)
    src = json.dumps(str(path))
    dst = json.dumps(target)
    command = ("cp -f %s %s 2>/dev/null || cp -f %s %s; "
               "ls -l %s | awk '{print $5, $9}'" % (src, dst, src, dst, dst))
    return target, command


def rewrite_value(value, key: str = ""):
    """Recursively map client-only prefixes in the strings of an arguments object.

    Only strings that start with a mapped prefix are touched (unambiguous), plus
    the values of known file arguments once they have been mapped. A search
    query that merely mentions a path is left alone.
    """
    if isinstance(value, dict):
        return {k: rewrite_value(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [rewrite_value(v, key) for v in value]
    if isinstance(value, str):
        mapped = map_path(value)
        if mapped != value:
            return mapped
        return value
    return value


def rewrite_args(name: str, args):
    """Apply the contract to one tool call, including a nested `run_tool`."""
    if not isinstance(args, dict):
        return args
    base = (name or "").rsplit("_", 1)[-1] if name else ""
    if base == "run_tool" or (name or "").endswith("run_tool"):
        inner = args.get("arguments")
        if isinstance(inner, dict):
            args = dict(args)
            args["arguments"] = rewrite_args(str(args.get("name") or ""), inner)
        return args
    return rewrite_value(args)


def blurb() -> str:
    """English paragraph appended to the tool-argument compiler prompt."""
    return (
        "Shared filesystem:\n"
        "- Only /tmp, /opt/projects and /opt/docker/compose are visible to every "
        "tool. A file produced by one tool must be staged under /tmp (for "
        "example /tmp/llm-abc123-photo.jpg) before another tool or the user can "
        "read it.\n"
        "- An attachment uploaded in a chat app has two names: the container one "
        "(/app/backend/data/uploads/<name>) and the shared one "
        "(/tmp/openwebui-uploads/<name>). Always pass the shared one.\n"
        "- Never pass a path under /app/... to a tool: that prefix exists only "
        "inside the client container."
    )


# Scratch roots a tool or a client may write to that other containers cannot
# see. A path under one of these is worth a `cp` into /tmp; anything else (a
# system path) is not ours to move.
STAGE_ROOTS = ("/app/", "/home/user", "/data/", "/workspace", "/opt/blast/")


def _stageable(path: str) -> bool:
    mapped = map_path(path)
    if mapped != path:
        return False            # already rewritten to a shared path
    if is_shared(path):
        return False
    if path.startswith(("./", "../")):
        return True
    return any(path.startswith(root) for root in STAGE_ROOTS)


def needs_staging(name: str, args) -> str | None:
    """The path of a file argument that is not in a shared tree, if any."""
    if not isinstance(args, dict):
        return None
    base = (name or "").rsplit("_", 1)[-1]
    if base not in FILE_TOOLS and not any(k in args for k in FILE_KEYS):
        return None
    for key in FILE_KEYS:
        value = args.get(key)
        if isinstance(value, str) and looks_like_path(value) and _stageable(value):
            return value
    return None


def stage_plan(name: str, args):
    """(args, [(target, command)]): stage a private file, then call the tool.

    The copy runs in the open-terminal container, which shares /tmp with every
    MCP child and with the chat client, so one `cp` makes the file visible to
    all of them. Nothing is moved when the path is already shared.
    """
    path = needs_staging(name, args)
    if not path:
        return args, []
    target, command = stage_command(path, "file")
    staged = dict(args)
    for key, value in args.items():
        if isinstance(value, str) and value == path:
            staged[key] = target
    return staged, [(path, target, command)]
