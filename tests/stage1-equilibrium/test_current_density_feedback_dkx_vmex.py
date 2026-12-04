"""Check VMEC-route DKX signs and SI normalization against pinned VMEX.

Both solver packages must be installed at their repository revisions. Redl is
compared with the kinetic current on a shared axisymmetric equilibrium, using
identical hydrogen/electron profiles and zero electric field. The equilibrium's
own current is not a reference for the kinetic prediction.
"""

import importlib.metadata
import json
from pathlib import Path
import tomllib
import time

import h5py
import numpy as np
from numpy.testing import assert_allclose
import pytest

from common.current_density_feedback_contract import artifact
from tests.helpers.stage_import import load_stage_module

pytestmark = pytest.mark.stage_env
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def solvers(monkeypatch):
    features = tomllib.loads((ROOT / "stages/pixi.toml").read_text())["feature"]
    for name in ("dkx", "vmex"):
        try:
            package = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            pytest.skip("This cross-solver check requires both pinned DKX and VMEX")
        provenance = json.loads(package.read_text("direct_url.json") or "{}")
        expected = features[name]["pypi-dependencies"][name]["rev"]
        assert provenance.get("vcs_info", {}).get("commit_id") == expected
    monkeypatch.setenv("DKX_CORES", "2")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    import dkx
    dkx.configure()
    adapter = load_stage_module("stages/stage1-equilibrium/current_density_feedback.py")
    helpers = adapter.load_vmex_helpers()
    return dkx, adapter, helpers


@pytest.mark.parametrize("flux_sign", [-1, 1])
def test_vmec_route_current_and_coupled_feedback_converges(tmp_path, solvers, flux_sign):
    dkx, adapter, helpers = solvers
    from vmex.core.bootstrap import KineticProfiles, j_dot_B_redl

    runner = load_stage_module("stages/stage1-equilibrium/run_vmex.py")
    scan = load_stage_module("stages/stage3-neoclassical/dkx_radial_scan.py")
    from tests.orchestration.test_j_subloop import _write_run, _run
    from src.utils import resolve_pipeline_paths
    from src.j_subloop import current_paths
    import yaml

    _, config, paths = _write_run(tmp_path, max_iters=30)
    config["current_density_feedback"].update(relaxation=1., rel_tol=1e-7, abs_tol=1e-5)
    applied = Path(paths["s1_input"])
    ns = 9 if flux_sign < 0 else 33
    pressure = 0 if flux_sign < 0 else 1000
    # A circular axisymmetric surface is within Redl's intended geometry. B is
    # about 2.5 T, so a missing magnetic normalization cannot pass this check.
    applied.write_text(
        f"&INDATA\n NFP=1, MPOL=3, NTOR=0, NS_ARRAY={ns}, NITER_ARRAY=1000, FTOL_ARRAY=1e-10,\n"
        f" NCURR=0, AI=0.4, AM={pressure}, {-pressure}, PHIEDGE={flux_sign * 2.5 * np.pi * .1**2:.17g},\n"
        " RBC(0,0)=1, RBC(0,1)=0.1, ZBS(0,1)=0.1,\n/\n"
    )
    surfaces = np.array([.3, .7, 1.0]) if flux_sign < 0 else np.arange(1, 9)/8
    # A 700 eV plasma keeps the bootstrap coupling weak enough for the loop to
    # converge within the 30-pass cap at relaxation 1.0.
    profiles = KineticProfiles(
        ne_coeffs=np.array([1e19, -.05e19]),
        Te_coeffs=np.array([7e2, -.35e2]), Ti_coeffs=np.array([7e2, -.35e2]),
    )
    counts = {"vmex": 0, "dkx": 0}
    residuals, thresholds = [], []
    outcome = "failed"
    started = time.monotonic()

    def execute(**call):
        cfg = yaml.safe_load(Path(call["config_path"]).read_text())
        inner = resolve_pipeline_paths(cfg)
        wout_path = Path(inner["s1_output"])
        wout_path.parent.mkdir(parents=True, exist_ok=True)
        assert runner.run_vmex(Path(inner["s1_input"]), wout_path, "cpu") == 0
        counts["vmex"] += 1
        wout = helpers.read_wout(wout_path)
        geometry = helpers.geometry(wout, surfaces)
        redl, _ = j_dot_B_redl(profiles, geometry, helicity_n=0)
        measured = []
        for index, surface in enumerate(surfaces):
            native_path = wout_path.parent / f"dkx_{index}.h5"
            run = dkx.run(
                out=native_path, geometryScheme=5, equilibriumFile=str(wout_path),
                VMECRadialOption=0, inputRadialCoordinate=1, psiN_wish=float(surface),
                inputRadialCoordinateForGradients=1, Zs=[1.0, -1.0], mHats=[1.0, 5.446170214e-4],
                nHats=[.1 * (1 - .05 * surface)] * 2, THats=[.7 * (1 - .05 * surface)] * 2,
                dNHatdpsiNs=[-.005] * 2, dTHatdpsiNs=[-.035] * 2,
                Delta=4.5694e-3, alpha=1.0, nu_n=8.330e-3, Er=0.0, collisionOperator=0,
                includePhi1=False, Ntheta=17, Nzeta=1, Nxi=16, NL=4, Nx=5,
                solverTolerance=1e-8, emit=None,
            )
            counts["dkx"] += 1
            assert run.solve_result.converged
            native = dkx.read_output(native_path)
            measured.append(scan._extract_current(native, 2))
            assert_allclose(np.asarray(native["psiAHat"]).item(), wout.phi[-1] / (2 * np.pi), rtol=1e-14)
        jdotb = np.array([row["JdotB"] for row in measured])
        b2 = np.array([row["B2"] for row in measured])
        assert_allclose(b2, geometry.fsa_B2, rtol=1e-3)
        assert np.all(b2 > 5.0)
        assert np.all(np.sign(jdotb[:-1]) == np.sign(np.asarray(redl)[:-1]))
        # The modest angular and velocity grids retain the existing scale check.
        # This allowance concerns Redl versus kinetic current, not convergence.
        if counts["vmex"] == 1:
            assert_allclose(jdotb[:-1] / np.asarray(redl)[:-1], 1.0, rtol=.5)
        aggregate = Path(inner["s3_output"])
        aggregate.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(aggregate, "w") as stream:
            group = stream.create_group("current")
            group.attrs.update(measured[0]["meta"], wout_sha256=artifact(wout_path)["sha256"])
            for name in ("s", "rho", "JdotB", "B2", "J"):
                group[name] = [row[name] for row in measured]
        # Geometry scheme 5 reads WOUT directly. The controller still binds the
        # unused Boozer artifact into its normal provenance contract.
        boozer = Path(inner["s2_output"])
        boozer.parent.mkdir(parents=True, exist_ok=True)
        boozer.write_text("VMEC-route coupled regression\n")
        output = current_paths(inner["output_dir"])
        result = adapter.run_adapter(
            aggregate=aggregate, wout=wout_path, applied_input=Path(inner["s1_input"]),
            candidate=Path(output["candidate"]), record=Path(output["record"]), boozer=boozer,
            settings_path=Path(cfg["current_density_feedback_pass"]["context"]),
        )
        residuals.append(result["residual"])
        thresholds.append(result["threshold"])
        if result["candidate_kind"] == "akima":
            assert np.sign(result["curtor_A"]) == np.sign(wout.phi[-1] * jdotb[-1])

    try:
        accepted = _run(config, paths, execute, ROOT)
        result = json.loads(Path(accepted["current_density_feedback_record"]).read_text())
        assert result["status"] == "converged"
        assert result["residual"] <= result["threshold"]
        outcome = "converged"
    finally:
        evidence = dict(flux_sign=flux_sign, ns=ns, measured_surfaces=len(surfaces),
                        wall_seconds=time.monotonic()-started, solver_calls=counts,
                        residuals=residuals, thresholds=thresholds, outcome=outcome)
        (tmp_path / "coupled_evidence.json").write_text(json.dumps(evidence, indent=2))
        print(json.dumps(evidence))
