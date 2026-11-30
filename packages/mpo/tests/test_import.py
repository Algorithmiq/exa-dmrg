"""Smoke test: the compiled _dmrg extension imports and exposes version()."""

from __future__ import annotations

import _dmrg_mpo as _dmrg

v = _dmrg.version()
assert isinstance(v, str) and v, f"unexpected version: {v!r}"
print("import OK, _dmrg.version() =", v)
