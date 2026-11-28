"""The declared sibling floors name the releases this library is built against.

The floors live in ``pyproject.toml``; these tests read them without installing.
"""

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

FLOORS = {
    "hwoutils": Version("4.0.0"),
    "optixstuff": Version("8.0.0"),
    "physicaloptix": Version("5.0.0"),
}
RUNTIME = {"hwoutils", "optixstuff", "physicaloptix"}


def _requirements():
    """Yield (group, Requirement) for every declared dependency."""
    project = tomllib.loads(PYPROJECT.read_text())["project"]
    for text in project["dependencies"]:
        yield "dependencies", Requirement(text)
    for extra, texts in project.get("optional-dependencies", {}).items():
        for text in texts:
            yield f"extra:{extra}", Requirement(text)


def _floor(requirement):
    lowers = [
        Version(s.version) for s in requirement.specifier if s.operator in (">=", "==")
    ]
    return max(lowers) if lowers else None


def test_runtime_floors_are_declared():
    """The runtime dependencies on sibling libraries carry the release floors."""
    floors = {
        req.name: _floor(req)
        for group, req in _requirements()
        if group == "dependencies" and req.name in FLOORS
    }
    assert floors == {name: FLOORS[name] for name in RUNTIME}


def test_every_sibling_pin_is_at_or_above_its_floor():
    """No dependency or extra names an older sibling than the release set."""
    seen = set()
    for group, req in _requirements():
        if req.name in FLOORS:
            seen.add(req.name)
            floor = _floor(req)
            assert floor is not None, f"{req.name} is unpinned in {group}"
            assert floor >= FLOORS[req.name], f"{req.name} floor in {group}"
    assert seen == set(FLOORS)
