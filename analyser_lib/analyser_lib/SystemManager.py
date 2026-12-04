import subprocess as sp
from pathlib import Path
import shutil
from dataclasses import dataclass

@dataclass
class SystemInfo:
    system_name: str
    system_path: Path
    system_step: str

