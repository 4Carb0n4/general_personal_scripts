import subprocess as sp
from pathlib import Path
from analyser_lib.DirectoryIterator import DirectoryIterator

VACF_SCRIPT = Path("/home1/ldk/works/scripts/vacf/VACF.py")
VACF_DISTIN_SCRIPTS = Path("/home1/ldk/works/scripts/vacf/VACF_distinguish.py")
INTEGRATION_SCRIPT = Path("/home1/ldk/works/scripts/vacf/VACF_integration.py")

# input ===
ROOT = Path("/home1/ldk/works/hydrogels/aa_gmx")
SYSTEMS = ["30wt", "40wt", "45wt", "50wt", "60wt", "70wt", ]
# steps,substeps
MAT_STEPS = "250vacf"
MAT_SUBSTEP = ["250vacf0", "250vacf2", "250vacf4", "250vacf6", "250vacf8", ]
MAT_DICT = {MAT_STEPS: MAT_SUBSTEP, }

# output ===
OUT_ROOT = ROOT / "trans"
# SYSTEMS
REGULAR_STEP = "250regular"
STAY_STEP = "250stay"
# output do not exist substep

# cal ===
GPU_ID = 0  # do not use gpu

# ===


materials = DirectoryIterator(ROOT, SYSTEMS, MAT_DICT)

# ------------------------------

for sys_name, step_name, substep_name, mat_dir in materials.iter():
    regular_dir = OUT_ROOT / sys_name / REGULAR_STEP
    stay_dir = OUT_ROOT / sys_name / STAY_STEP

    regular_dir.mkdir(parents=True, exist_ok=True)
    stay_dir.mkdir(parents=True, exist_ok=True)

    topol = mat_dir / "topol.tpr"
    raw_trr = mat_dir / f"{substep_name}.trr"
    whole_trr = mat_dir / f"{substep_name}-pbc-whole.trr"

    regular_xvg = regular_dir / f"{sys_name}_{substep_name}.xvg"
    stay_xvg = stay_dir / f"{sys_name}_{substep_name}.xvg"

    # 1. 处理周期性边界
    cmd_trjconv = [
        "gmx", "trjconv",
        "-f", raw_trr,
        "-s", topol,
        "-o", whole_trr,
        "-pbc", "whole",
    ]

    sp.run(cmd_trjconv, input=b"0\n", check=True, cwd=mat_dir)

    # 2. 计算 regular VACF
    cmd_vacf_regular = [
        "python", VACF_SCRIPT,
        "-ref", "mono_com",
        "-sel", "sol_com",
        "-cal", "sol_O",
        "-r", "4.68,6.26,8.88",
        "--end", "1",
        "-f", whole_trr,
        "-p", topol,
        "-o", regular_xvg,
        "--cache", ROOT / "mono_indices.npz",
    ]
    sp.run(cmd_vacf_regular, check=True, cwd=mat_dir)

    # 3. 计算 stay VACF
    cmd_vacf_stay = [
        "python", VACF_DISTIN_SCRIPTS,
        "-ref", "mono_com",
        "-sel", "sol_com",
        "-cal", "sol_O",
        "-r", "4.68,6.26,8.88",
        "--end", "1",
        "-f", whole_trr,
        "-p", topol,
        "-o", stay_xvg,
        "--cache", ROOT / "mono_indices.npz",
        "--dump",
    ]
    sp.run(cmd_vacf_stay, check=True, cwd=mat_dir)

    # 4. 积分 regular VACF
    cmd_inte_regular = [
        "python", INTEGRATION_SCRIPT,
        regular_xvg,
        "-o", regular_dir / f"{sys_name}_{substep_name}_inte.xvg",
    ]
    sp.run(cmd_inte_regular, check=True, cwd=OUT_ROOT)

    # 5. 积分 stay VACF
    cmd_inte_stay = [
        "python", INTEGRATION_SCRIPT,
        stay_xvg,
        "-o", stay_dir / f"{sys_name}_{substep_name}_inte.xvg",
    ]
    sp.run(cmd_inte_stay, check=True, cwd=OUT_ROOT)
