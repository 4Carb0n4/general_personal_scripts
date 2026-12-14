import shutil
import subprocess as sp
from pathlib import Path

from analyser_lib.DirectoryIterator import DirectoryIterator

# ----------------------------------
ROOT = Path("/home1/ldk/works/hydrogels/aa_gmx")

SYSTEM_NAME = ["50wt", "60wt", "70wt"]
STEP_NAME = ["vacf"]

INITIAL_GRO = Path("/home1/ldk/works/hydrogels/aa_gmx/45wt/npt-c/npt9/npt9.gro")
TOPOL = Path("/home1/ldk/works/hydrogels/aa_gmx/45wt/topol.top")

MDP_DIR = Path("/home1/ldk/works/hydrogels/aa_gmx/mdp")

GPU_ID = 2

# ======
MAX_WARNINGS = 1
NTMPI = 1
NTOMP = 6
# ======
GPU_AFFINITY = {
    0: ("0-5", 0),
    1: ("6-11", 0),
    2: ("12-17", 1),
    3: ("18-23", 1),
}
# ----------------------------------


def get_mdp_files(mdp_dir: Path, step_names: list[str]):
    mdp_files = {}

    for step in step_names:
        mdps = sorted(mdp_dir.glob(f"{step}[0-9].mdp"))

        if not mdps and (mdp_dir / f"{step}.mdp").is_file():
            mdps = [mdp_dir / f"{step}.mdp"]

        if not mdps:
            raise ValueError(f"MDP file {step} not found")

        mdp_files[step] = {
            mdp.stem: mdp for mdp in mdps
        }

    return mdp_files


def get_initial_gro(system: str) -> Path:
    reference_system = TOPOL.parent.name
    gro_parts = list(INITIAL_GRO.parts)
    gro_parts[gro_parts.index(reference_system)] = system
    return Path(*gro_parts)


def prepare_topol(system: str) -> Path:
    system_root = ROOT / system
    top = system_root / "topol.top"
    if not top.is_file():
        raise ValueError(f"Topol.top file {system} not found")
        system_root.mkdir(parents=True, exist_ok=True)
        source_top = TOPOL.parent.parent / system / TOPOL.name
        shutil.copy(source_top, top)
    return top


def gmx_grompp(mdp, gro, cpt, top, output):
    command = [
        "gmx", "grompp",
        "-f", str(mdp),
        "-c", str(gro),
        "-p", str(top),
        "-o", str(output / "topol.tpr"),
        "-maxwarn", str(MAX_WARNINGS),
    ]
    if cpt.is_file():
        command.extend(["-t", str(cpt)])

    sp.run(command, check=True, cwd=output)


def gmx_mdrun(output:Path,):
    command = [
        "gmx", "mdrun",
        "-s", str(output / "topol.tpr"),
        "-deffnm", output.name,
        "-ntmpi", str(NTMPI),
        "-ntomp", str(NTOMP),
    ]

    if GPU_ID is not None:
        cpu_list, numa_node = GPU_AFFINITY[GPU_ID]

        command = [
            "numactl",
            f"--physcpubind={cpu_list}",
            f"--preferred={numa_node}",
        ] + command

        command.extend([
            "-gpu_id", str(GPU_ID),
            "-nb", "gpu",
            "-pin", "off",
        ])

    sp.run(command, check=True, cwd=output)


def main():
    mdp_files = get_mdp_files(MDP_DIR, STEP_NAME)

    steps = {
        step: list(mdps)
        for step, mdps in mdp_files.items()
    }

    directories = DirectoryIterator(
        ROOT, SYSTEM_NAME, steps
    )

    for system, nodes in directories.groupby("system"):
        gro = get_initial_gro(system)
        top = prepare_topol(system)

        for _sys, step, substep, output in nodes:
            mdp = mdp_files[step][substep]

            output.mkdir(parents=True, exist_ok=True)
            cpt = gro.with_suffix(".cpt")

            gmx_grompp(mdp, gro, cpt, top, output)
            gmx_mdrun(output)

            gro = output / f"{output.name}.gro"


if __name__ == "__main__":
    main()
