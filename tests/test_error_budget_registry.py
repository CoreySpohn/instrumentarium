"""Static Bonferroni allocations for the stochastic decisions of this library.

Every test that accepts or rejects on a random draw takes its level from
``register``, which looks the decision up in ``ALLOCATIONS``. The families sum
to at most ``TOTAL_LEVEL``, and the source check below fails when a test
registers a name the table does not hold or a table row has no test.
"""

import ast
from dataclasses import dataclass
from math import fsum
from pathlib import Path

import pytest

TOTAL_LEVEL = 1e-3
DRAW_SHAPE = (3, 4)
DRAW_STATISTICS = (
    *(("row", i) for i in range(DRAW_SHAPE[0])),
    *(("column", j) for j in range(DRAW_SHAPE[1])),
    *(("pixel", i, j) for i in range(DRAW_SHAPE[0]) for j in range(DRAW_SHAPE[1])),
)
MOMENT_CHANGES = ("none", "no slope", "no row", "no column")
MOMENT_SIGNALS = (0.01, 1.0, 100.0)
MOMENT_OFFSETS = (None, 3.0)
MOMENT_CELLS = tuple(
    (changes, signal, offset, statistic)
    for changes in MOMENT_CHANGES
    for signal in MOMENT_SIGNALS
    for offset in MOMENT_OFFSETS
    for statistic in ("mean", "variance")
)


@dataclass(frozen=True)
class Decision:
    """An individual decision and its total allocation across all tails."""

    name: str
    tails: int
    level: float

    @property
    def tail_level(self):
        """Level of one tail."""
        return self.level / self.tails


@dataclass(frozen=True)
class Allocation:
    """A static family with a level shared equally among its named decisions."""

    names: tuple[str, ...]
    tails: int
    level: float


# Keys also describe the literal parts of each registration in the test sources.
ALLOCATIONS = {
    "N4 draw {}": Allocation(
        tuple(f"N4 draw {cell}" for cell in DRAW_STATISTICS), 2, 1e-4
    ),
    "N4 moment {}": Allocation(
        tuple(f"N4 moment {cell}" for cell in MOMENT_CELLS), 2, 1e-4
    ),
}
UNSPENT_LEVEL = TOTAL_LEVEL - fsum(row.level for row in ALLOCATIONS.values())


def register(name, *, tails, level):
    """Look up a decision without changing the budget during collection."""
    for row in ALLOCATIONS.values():
        if name in row.names:
            if tails != row.tails or level != row.level / len(row.names):
                raise ValueError(f"mismatched stochastic allocation for {name}")
            return Decision(name, tails, level)
    raise ValueError(f"unknown stochastic decision {name}")


def test_stochastic_error_budget():
    """The allocations are distinct and sum to at most the library budget."""
    names = [name for row in ALLOCATIONS.values() for name in row.names]
    assert len(names) == len(set(names))
    assert all(row.tails > 0 and row.level > 0 for row in ALLOCATIONS.values())
    assert fsum(row.level for row in ALLOCATIONS.values()) <= TOTAL_LEVEL


def test_register_validates_each_request():
    """A misspelled generated name or changed per-cell budget must fail."""
    name = f"N4 draw {DRAW_STATISTICS[0]}"
    level = 1e-4 / len(DRAW_STATISTICS)
    assert register(name, tails=2, level=level).tail_level == level / 2
    with pytest.raises(ValueError, match="unknown"):
        register("N4 draw unknown", tails=2, level=level)
    with pytest.raises(ValueError, match="mismatched"):
        register(name, tails=1, level=level)
    with pytest.raises(ValueError, match="mismatched"):
        register(name, tails=2, level=2 * level)


def _registration_names(arg):
    """Resolve a source literal or family pattern to its allocated names."""
    if isinstance(arg, ast.JoinedStr):
        pattern = "".join(
            part.value if isinstance(part, ast.Constant) else "{}"
            for part in arg.values
        )
        assert pattern in ALLOCATIONS, pattern
        return ALLOCATIONS[pattern].names
    assert isinstance(arg, ast.Constant) and isinstance(arg.value, str), ast.dump(arg)
    assert any(arg.value in row.names for row in ALLOCATIONS.values()), arg.value
    return (arg.value,)


def test_registry_matches_test_sources():
    """Check direct registrations in every test file without importing them."""
    used = set()
    registry = Path(__file__)
    for path in registry.parent.rglob("*.py"):
        if path == registry:
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[-1] == registry.stem:
                    # Consumers validate allocations through register().
                    assert all(
                        a.name == "register" or a.name in _SHARED_TABLES
                        for a in node.names
                    ), path
            if not (isinstance(node, ast.Call) and _is_register(node.func)):
                continue
            arg = (
                node.args[0]
                if node.args
                else next(kw.value for kw in node.keywords if kw.arg == "name")
            )
            names = _registration_names(arg)
            assert used.isdisjoint(names), (path, node.lineno, "duplicate allocation")
            used.update(names)
    assert used == {name for row in ALLOCATIONS.values() for name in row.names}


_SHARED_TABLES = {
    "DRAW_SHAPE",
    "DRAW_STATISTICS",
    "MOMENT_CELLS",
    "MOMENT_CHANGES",
    "MOMENT_OFFSETS",
    "MOMENT_SIGNALS",
}


def _is_register(func):
    return (isinstance(func, ast.Name) and func.id == "register") or (
        isinstance(func, ast.Attribute) and func.attr == "register"
    )
