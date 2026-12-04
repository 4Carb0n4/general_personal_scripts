"""Define, index, and create a configured System / Step / Substep directory tree."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DirectoryNode:
    """A directory at one of the three configured levels."""

    system: str
    step: str | None
    substep: str | None
    path: Path


class DirectoryMatrix:
    """An ordered directory layout with optional per-system step tables."""

    def __init__(
        self,
        root: str | Path,
        systems: Iterable[str],
        steps: Mapping[str, Iterable[str]],
        *,
        system_steps: Mapping[str, Mapping[str, Iterable[str]]] | None = None,
    ) -> None:
        self.root = Path(root)
        default_steps = {
            step: {name: name for name in substeps}
            for step, substeps in steps.items()
        }
        overrides = {} if system_steps is None else system_steps
        self._systems: dict[str, dict[str, dict[str, str]]] = {}
        self._step_order = dict.fromkeys(default_steps)

        for system in systems:
            if system in overrides:
                system_layout = {
                    step: {name: name for name in substeps}
                    for step, substeps in overrides[system].items()
                }
            else:
                system_layout = default_steps

            self._systems[system] = system_layout
            self._step_order.update(dict.fromkeys(system_layout))

    def get(
        self, system: str, step: str | None = None, substep: str | None = None
    ) -> DirectoryNode:
        """Return a node at any configured level."""
        steps = self._systems[system]
        directory = self.root / system

        if step is not None or substep is not None:
            substeps = steps[step]
            directory /= step
            if substep is not None:
                directory /= substeps[substep]

        return DirectoryNode(system, step, substep, directory)

    def path(
        self, system: str, step: str | None = None, substep: str | None = None
    ) -> Path:
        """Return the path for a configured index."""
        return self.get(system, step, substep).path

    def __getitem__(self, index: str | tuple[str, ...]) -> DirectoryNode:
        return self.get(index) if isinstance(index, str) else self.get(*index)

    def iter_nodes(
        self, order: tuple[str, str, str] = ("system", "step", "substep")
    ) -> Iterator[DirectoryNode]:
        """Yield leaf nodes, including steps with no substeps."""
        cells = {
            ("system", "step", "substep"): (
                (system, step, substeps)
                for system, steps in self._systems.items()
                for step, substeps in steps.items()
            ),
            ("step", "system", "substep"): (
                (system, step, steps[step])
                for step in self._step_order
                for system, steps in self._systems.items()
                if step in steps
            ),
        }[order]

        for system, step, substeps in cells:
            for substep in substeps or (None,):
                yield self.get(system, step, substep)

    def select(
        self,
        *,
        system: str | None = None,
        step: str | None = None,
        substep: str | None = None,
    ) -> Iterator[DirectoryNode]:
        """Yield leaves matching all supplied filters in system-first order."""
        for node in self.iter_nodes():
            if (
                (system is None or node.system == system)
                and (step is None or node.step == step)
                and (substep is None or node.substep == substep)
            ):
                yield node

    def groupby(self, dimension: str) -> dict[str, list[DirectoryNode]]:
        """Group leaf nodes by system or step, preserving traversal order."""
        second = {"system": "step", "step": "system"}[dimension]
        groups: dict[str, list[DirectoryNode]] = {}

        for node in self.iter_nodes((dimension, second, "substep")):
            key = node.system if dimension == "system" else node.step
            groups.setdefault(key, []).append(node)

        return groups

    @staticmethod
    def create(nodes: Iterable[DirectoryNode]) -> None:
        """Create the supplied directories and their parents."""
        for node in nodes:
            node.path.mkdir(parents=True, exist_ok=True)
