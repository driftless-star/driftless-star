"""Run local pinned VMEX and DKX tests using their installed stage environments."""

from pathlib import Path
from importlib.util import find_spec
import os
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    stage_envs = root / "stages/.pixi/envs"
    if Path(sys.prefix).resolve() != (stage_envs / "stage-1-vmex").resolve():
        raise SystemExit("Run this launcher with stages/.pixi/envs/stage-1-vmex/bin/python")
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    dkx_site = stage_envs / "stage-3-dkx/lib" / version / "site-packages"
    test_sites = sorted((root / ".pixi/envs/test/lib").glob("python*/site-packages"))
    if not dkx_site.is_dir() or not test_sites:
        raise SystemExit("Install the locked test, stage-1-vmex, and stage-3-dkx environments first")
    # Keep the active VMEX environment's native packages ahead of test dependencies.
    sys.path.extend([str(root), str(root / "stages"), str(dkx_site), *(str(p) for p in test_sites)])
    for package in ("pytest", "vmex", "dkx"):
        if find_spec(package) is None:
            raise SystemExit(f"Required package {package} is missing from the installed test environments")
    os.chdir(root)
    import pytest
    return pytest.main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
