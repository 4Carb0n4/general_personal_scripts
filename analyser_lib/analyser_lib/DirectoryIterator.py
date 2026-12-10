from pathlib import Path
from itertools import product, groupby
from operator import itemgetter


class DirectoryIterator:
    """Generate paths for systems, steps, and optional substeps."""

    def __init__(self, root:str|Path, systems:list[str], steps:dict[str, list[str]|None]):
        """Configure the directory layout.

        Args:
            root: Base directory for all systems.
            systems: System names in traversal order.
            steps: Mapping of step names to substep names. Use an empty
                sequence for a step with no substeps.
        """
        self.root = Path(root)
        self.systems = tuple(systems)
        self.steps = {
            step: tuple(substeps)
            for step, substeps in steps.items()
        }

    def iter(self, order="system"):
        """Iterate over the configured paths.

        Args:
            order: Outer loop, either "system" or "step".

        Yields:
            A tuple of (system, step, substep, path). Substep is an empty
            string when the step has no substeps.
        """
        axes = {
            "system": product(self.systems, self.steps),
            "step": (
                (system, step)
                for step, system in product(self.steps, self.systems)
            ),
        }

        for system, step in axes[order]:
            for substep in self.steps[step] or ("",):
                yield (
                    system,
                    step,
                    substep,
                    self.root / system / step / substep
                )

    def groupby(self, order="system"):
        """Group directory entries by system or step.

        Args:
            order: Grouping key, either "system" or "step".

        Returns:
            An iterator of (key, entries) pairs, where entries is an iterator.
        """
        keys = {
            "system": itemgetter(0),
            "step": itemgetter(1),
        }
        return groupby(self.iter(order), key=keys[order])

    def __iter__(self,order="system"):
        """Return an iterator over entries in system-first order."""
        return self.iter(order)

    @staticmethod
    def get_step_info(system:str,directory:Path)->tuple[str,str]:
        dir_parts = directory.parts
        step = dir_parts[dir_parts.index(system) + 1]
        substep = dir_parts[dir_parts.index(system) + 2]
        return  step, substep

