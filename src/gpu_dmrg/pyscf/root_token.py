"""`RootToken`, the ``ci`` object `DMRGCI` hands to PySCF.

The state itself lives in the engine session, so PySCF's ``mc.ci`` holds a token: the run counter
of the solve that produced it, as an int, and the root it names. PySCF passes it back as the first
argument of every ``make_rdm*`` and ``spin_square`` call.
"""

from __future__ import annotations

from typing import Self, TypeGuard

__all__ = ["RootToken", "is_token_list"]


class RootToken(int):
    """An int (the solve's run counter) that also names a root of that solve, 0 by default."""

    root: int

    def __new__(cls, value: int, root: int = 0) -> Self:
        """``RootToken(ncall, root)``."""
        tok = super().__new__(cls, value)
        tok.root = int(root)
        return tok

    def __reduce__(self) -> tuple[type[RootToken], tuple[int, int]]:
        """Pickles with its root."""
        return (RootToken, (int(self), self.root))

    def __repr__(self) -> str:
        """``RootToken(3, root=1)``."""
        return f"RootToken({int(self)}, root={self.root})"


def is_token_list(
    x: object,
) -> TypeGuard[list[RootToken] | tuple[RootToken, ...]]:
    """A list or tuple of `RootToken`s, what a several-root solve hands back as ``ci``."""
    return (
        isinstance(x, (list, tuple))
        and len(x) > 0
        and all(isinstance(t, RootToken) for t in x)
    )
