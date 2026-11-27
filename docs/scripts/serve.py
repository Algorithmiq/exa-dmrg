# Copyright 2026 Algorithmiq
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Serves the static export in docs/out for a local preview.

The export names a page `theory/10-memory.html` and links to it as `/theory/10-memory`, which
GitHub Pages resolves. This server does the same, so the preview needs no Node process.

Usage: python3 docs/scripts/serve.py [port]
"""

from __future__ import annotations

import functools
import http.server
import pathlib
import sys

OUT = pathlib.Path(__file__).resolve().parent.parent / "out"


class Handler(http.server.SimpleHTTPRequestHandler):
    """Static files, with `<path>.html` for a path that names no file."""

    def translate_path(self, path: str) -> str:
        """Maps a URL path to a file of the export.

        The export also writes a directory `<path>/` with the data of a page, without an
        `index.html`. The page `<path>.html` goes before such a directory.
        """
        local = pathlib.Path(super().translate_path(path))
        page = local.with_name(local.name + ".html")
        no_file = not local.exists() or (
            local.is_dir() and not (local / "index.html").exists()
        )
        if no_file and page.exists():
            return str(page)
        return str(local)


def main() -> None:
    """Serves docs/out on localhost."""
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8123
    handler = functools.partial(Handler, directory=str(OUT))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        print(f"serving {OUT} on http://localhost:{port}")
        server.serve_forever()


if __name__ == "__main__":
    main()
