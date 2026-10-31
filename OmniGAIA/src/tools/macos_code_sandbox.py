"""Seatbelt isolation for the calculation tool on macOS."""

import json
import mimetypes
from pathlib import Path
import sys


def sandbox_command(work_dir: Path, child_source: str) -> list[str]:
    """Allow libraries and a disposable work directory, with no network access."""

    read_roots = [
        "/System",
        "/usr",
        "/Library/Apple",
        "/private/var/db/dyld",
        "/private/var/db/timezone",
        str(Path(sys.base_prefix).resolve()),
        str(Path(sys.prefix).resolve()),
        str(work_dir),
    ]
    read_rules = "\n".join(f"(subpath {json.dumps(path)})" for path in read_roots)
    # Python's mimetypes module opens system MIME tables during library imports.
    mime_rules = "\n".join(
        f"(literal {json.dumps(str(Path(path).resolve()))})"
        for path in mimetypes.knownfiles
    )
    # dyld needs the root directory itself; its descendants remain denied.
    profile = f"""(version 1)
(deny default)
(allow process-exec sysctl-read mach-lookup)
(allow signal (target self))
(allow file-read-metadata)
(allow file-read* {read_rules} {mime_rules}
    (literal "/")
    (literal "/dev/null") (literal "/dev/urandom") (literal "/dev/random"))
(allow file-write* (subpath {json.dumps(str(work_dir))}) (literal "/dev/null"))
"""

    return ["/usr/bin/sandbox-exec", "-p", profile, sys.executable, "-I", "-c", child_source]
