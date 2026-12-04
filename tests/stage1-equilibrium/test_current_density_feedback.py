"""Numerical and completion invariants for the current adapter."""

import json
import os
from pathlib import Path
import stat
from types import SimpleNamespace

import h5py
import numpy as np
from numpy.testing import assert_allclose
import pytest

from common.current_density_feedback_contract import artifact, resolve_settings
from common.dkx_current import CURRENT_NORMALIZATION, CURRENT_UNITS
from tests.helpers.current_feedback import spline_evidence
from tests.helpers.stage_import import load_stage_module

m = load_stage_module("stages/stage1-equilibrium/current_density_feedback.py")


def wout_fixture(ns=9, *, phi=-2.0, signgs=-1, slope=0.0, curvature=0.0):
    full = np.linspace(0, 1, ns)
    half = (np.arange(1, ns) - 0.5) / (ns - 1)
    return SimpleNamespace(ns=ns, phi=phi * full, signgs=signgs,
                           pres=np.r_[0.0, 100.0 + slope * half + curvature * half**3],
                           buco=np.r_[0.0, signgs * m.MU0 / (2 * np.pi) * 3 * half], ctor=3.0)


def test_buco_current_uses_signed_geometry_and_half_mesh_edge():
    for signgs in (-1, 1):
        wout = wout_fixture(signgs=signgs)
        assert_allclose(m.enclosed_from_wout(wout, np.array([0, 0.2, 1])), [0, 0.6, 3])
        naive_last = signgs * 2 * np.pi / m.MU0 * wout.buco[-1]
        assert naive_last != pytest.approx(wout.ctor)


def test_compare_uses_same_dkx_field_for_both_profiles():
    settings = {"abs_tol": 1.0, "rel_tol": 0.1}
    residual, threshold = m.compare_current(
        np.array([2.0, -12.0]), np.array([0.0, -6.0]), np.array([4.0, 9.0]), settings,
    )
    assert residual == 2.0
    assert threshold == 1.4
    assert m.current_threshold(np.array([2.0, -12.0]), np.array([4.0, 9.0]), settings) == 1.4


@pytest.mark.parametrize("aphi,bloat", [([2, 0], 1), ([1, .1], 1), ([1, 0], 2)])
def test_unsupported_radial_mapping(aphi, bloat):
    with pytest.raises(ValueError, match="APHI"):
        m.validate_mapping(SimpleNamespace(aphi=aphi, bloat=bloat), wout_fixture())


def test_invalid_wout_grid():
    inp = SimpleNamespace(aphi=[1, 0], bloat=1)
    for wout in (wout_fixture(ns=4), wout_fixture(phi=0)):
        with pytest.raises(ValueError):
            m.validate_mapping(inp, wout)
    wout = wout_fixture()
    wout.phi[3] += .1
    with pytest.raises(ValueError, match="mesh"):
        m.validate_mapping(inp, wout)


def write_current(path, wout_path, values):
    with h5py.File(path, "w") as f:
        g = f.create_group("current")
        s = np.linspace(.1, 1, len(values))
        for key, data in dict(s=s, rho=np.sqrt(s), JdotB=values, B2=np.ones(len(s)), J=values).items():
            g[key] = data
        g.attrs.update(contract_version=1, wout_sha256=artifact(wout_path)["sha256"], **CURRENT_NORMALIZATION)
        for key, unit in CURRENT_UNITS.items():
            g.attrs[f"{key}_units"] = unit


def test_read_current_contract_and_provenance(tmp_path):
    wout = tmp_path / "wout.nc"
    wout.write_bytes(b"equilibrium")
    path = tmp_path / "current.h5"
    write_current(path, wout, [1, -2, 3])
    _, jdotb, b2 = m.read_current(path, wout)
    assert_allclose(jdotb, [1, -2, 3])
    with h5py.File(path, "a") as f:
        f["current"].attrs["reference_B_T"] = 2.0
    with pytest.raises(ValueError, match="normalization"):
        m.read_current(path, wout)
    write_current(path, wout, [1, -2, 3])
    wout.write_bytes(b"different equilibrium")
    with pytest.raises(ValueError, match="provenance"):
        m.read_current(path, wout)


@pytest.mark.parametrize("surfaces,message", [
    ([1.0], "at least two"), ([0., 1.], "s > 0"), ([.2, .98], "Edge extrapolation"),
])
def test_read_current_requires_two_samples_and_measured_edge(tmp_path, surfaces, message):
    wout = tmp_path / "wout.nc"
    wout.write_bytes(b"equilibrium")
    path = tmp_path / "current.h5"
    write_current(path, wout, np.ones(len(surfaces)))
    with h5py.File(path, "a") as h5:
        h5["current/s"][:] = surfaces
        h5["current/rho"][:] = np.sqrt(surfaces)
    with pytest.raises(ValueError, match=message):
        m.read_current(path, wout)


def adapter_case(tmp_path, monkeypatch, *, prediction=3.0):
    paths = {name: tmp_path / name for name in ("aggregate", "wout", "applied_input", "candidate", "record", "boozer")}
    paths["wout"].write_bytes(b"wout")
    paths["boozer"].write_bytes(b"boozer")
    paths["applied_input"].write_text("&INDATA NCURR=0, AI=0.4, AM=1, PHIEDGE=2 /\n")
    write_current(paths["aggregate"], paths["wout"], np.full(4, prediction))
    inputs = {}
    for name in ("common_config", "dkx_config", "effective_config"):
        file = tmp_path / name
        file.write_text(name)
        inputs[name] = str(file)
    settings_path = tmp_path / "settings.json"
    settings = resolve_settings({"current_density_feedback": {"enabled": True, "relaxation": .25}})
    settings_path.write_text(json.dumps({"settings": settings, "inputs": inputs}))
    paths["settings_path"] = settings_path
    wout = wout_fixture()
    inp = SimpleNamespace(aphi=[1.0], bloat=1.0, ncurr=0)
    helpers = SimpleNamespace(read_wout=lambda path: wout,
                              input_type=SimpleNamespace(from_file=lambda path: inp),
                              geometry=lambda w, s: SimpleNamespace(fsa_B2=np.ones_like(s)))
    monkeypatch.setattr(m, "load_vmex_helpers", lambda: helpers)
    monkeypatch.setattr(m, "wout_jdotb", lambda w, s, h, *, geometry: np.full_like(s, 3.0))
    return paths


def test_already_converged_copies_applied_input_without_rewrite(tmp_path, monkeypatch):
    paths = adapter_case(tmp_path, monkeypatch)
    def forbidden(*args, **kwargs):
        raise AssertionError("unnecessary rewrite")
    monkeypatch.setattr(m, "solve_enclosed_current", forbidden)
    result = m.run_adapter(**paths)
    assert result["status"] == "converged"
    assert result["residual"] == 0
    assert paths["candidate"].read_bytes() == paths["applied_input"].read_bytes()
    assert "NCURR=0" in paths["candidate"].read_text()
    assert set(result["artifacts"]) >= {"aggregate", "wout", "boozer", "applied_input", "candidate_input", "context"}


@pytest.mark.parametrize("failure", ["_write_candidate", "_write_record", "validate_record"])
def test_invalid_export_preserves_existing_candidate_and_record(tmp_path, monkeypatch, failure):
    paths = adapter_case(tmp_path, monkeypatch, prediction=12.0 if failure == "_write_candidate" else 3.0)
    paths["candidate"].write_text("accepted candidate")
    paths["record"].write_text("accepted record")
    def invalid(*args, **kwargs):
        raise ValueError("invalid export")
    monkeypatch.setattr(m, failure, invalid)
    with pytest.raises(ValueError, match="invalid export"):
        m.run_adapter(**paths)
    assert paths["candidate"].read_text() == "accepted candidate"
    assert paths["record"].read_text() == "accepted record"


@pytest.mark.parametrize("output", ["candidate", "record"])
@pytest.mark.parametrize("source", ["aggregate", "wout", "boozer", "settings_path", "applied_input", "common_config"])
def test_output_cannot_overwrite_any_source(tmp_path, monkeypatch, output, source):
    paths = adapter_case(tmp_path, monkeypatch)
    path = tmp_path / "common_config" if source == "common_config" else paths[source]
    original = path.read_bytes()
    paths[output] = path
    with pytest.raises(ValueError, match="distinct"):
        m.run_adapter(**paths)
    assert path.read_bytes() == original


@pytest.mark.parametrize("inputs", [{}, [], None])
def test_incomplete_context_preserves_outputs(tmp_path, monkeypatch, inputs):
    paths = adapter_case(tmp_path, monkeypatch)
    context = json.loads(paths["settings_path"].read_text())
    context["inputs"] = inputs
    paths["settings_path"].write_text(json.dumps(context))
    paths["candidate"].write_text("accepted candidate")
    paths["record"].write_text("accepted record")
    with pytest.raises(ValueError, match="context"):
        m.run_adapter(**paths)
    assert paths["candidate"].read_text() == "accepted candidate"
    assert paths["record"].read_text() == "accepted record"


def test_equilibrium_sign_error_rejected_even_for_small_current(monkeypatch):
    wout = wout_fixture()
    inp = SimpleNamespace(ncurr=1, pcurr_type="akima_spline_ip")
    half = np.array([.2, .5])
    monkeypatch.setattr(m, "serialized_current", lambda *args: (half, np.array([-1e-12, -1e-12])))
    with pytest.raises(ValueError, match="opposite current sign"):
        m.validate_applied_equilibrium(inp, wout, None)


def test_realized_current_density_applies_the_wout_lane_to_the_difference(monkeypatch):
    wout = wout_fixture()
    half = (np.arange(1, wout.ns) - .5) / (wout.ns - 1)
    realized = m.enclosed_from_wout(wout, half)
    lane = lambda view, s, geom: np.interp(s, half, view.signgs * 2 * np.pi / m.MU0 * view.buco[1:])
    helpers = SimpleNamespace(jdotb=lane)
    measured = (np.array([.5, 1.]), np.array([2., 4.]), np.array([4., 4.]))
    settings = {"abs_tol": 1e-10, "rel_tol": 1e-2}
    monkeypatch.setattr(m, "serialized_current", lambda *args: (half, realized - 1e-3 * (half >= .4)))
    result = m.validate_realized_current_density(SimpleNamespace(ncurr=1), wout, measured, settings, helpers,
                                                 geometry=None)
    assert result["realized_current_error"] == pytest.approx(1e-3 / 2)
    assert result["realized_current_bound"] == pytest.approx(.1 * (1e-10 + 1e-2 * 2))
    monkeypatch.setattr(m, "serialized_current", lambda *args: (half, realized - 1e-2 * (half >= .4)))
    with pytest.raises(ValueError, match="beyond the applied profile"):
        m.validate_realized_current_density(SimpleNamespace(ncurr=1), wout, measured, settings, helpers,
                                            geometry=None)


def test_adapter_checks_realized_current_density_for_prescribed_inputs(tmp_path, monkeypatch):
    paths = adapter_case(tmp_path, monkeypatch)
    inp = m.load_vmex_helpers().input_type.from_file(None)
    inp.ncurr, inp.pcurr_type = 1, "power_series"
    monkeypatch.setattr(m, "validate_applied_equilibrium",
                        lambda *args, **kwargs: {"equilibrium_error_A": 0., "equilibrium_bound_A": 1e-6})
    monkeypatch.setattr(m, "prescribed_jdotb", lambda inp, w, s, h, *, geometry: np.full_like(s, 3.0))
    received = {}
    def check(inp, wout, measured, settings, helpers, *, geometry):
        received.update(settings=settings, surfaces=measured[0].tolist(), b2=geometry.fsa_B2.tolist())
        return {"realized_current_error": 0.,
                "realized_current_bound": .1 * m.current_threshold(measured[1], measured[2], settings)}
    monkeypatch.setattr(m, "validate_realized_current_density", check)
    result = m.run_adapter(**paths)
    assert result["current_evaluation"] == "prescribed_profile"
    assert received == dict(settings=result["settings"], surfaces=np.linspace(.1, 1, 4).tolist(), b2=[1.] * 4)
    assert result["realized_current_bound"] == pytest.approx(.1 * 1.03)


def test_feedback_profile_is_checked_at_new_outer_boundary(tmp_path, monkeypatch):
    paths = adapter_case(tmp_path, monkeypatch)
    helpers = m.load_vmex_helpers()
    helpers.input_type.from_file = lambda path: SimpleNamespace(aphi=[1], bloat=1, ncurr=1, pcurr_type="akima_spline_ip")
    def fail(*args, **kwargs):
        raise ValueError("outer boundary sign mismatch")
    monkeypatch.setattr(m, "validate_applied_equilibrium", fail)
    with pytest.raises(ValueError, match="outer boundary sign"):
        m.run_adapter(**paths)


@pytest.mark.parametrize("umask,existing_mode,expected", [(0o022, None, 0o644), (0o007, None, 0o660),
                                                         (0o077, 0o640, 0o640)])
def test_adapter_outputs_use_umask_and_preserve_existing_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, umask: int, existing_mode: int | None, expected: int,
) -> None:
    paths = adapter_case(tmp_path, monkeypatch)
    if existing_mode is not None:
        for key in ("candidate", "record"):
            paths[key].write_text("previous output")
            paths[key].chmod(existing_mode)
    original_umask = os.umask(umask)
    try:
        m.run_adapter(**paths)
    finally:
        os.umask(original_umask)
    for key in ("candidate", "record"):
        assert stat.S_IMODE(paths[key].stat().st_mode) == expected


def test_failed_record_publication_rejects_interrupted_pair(tmp_path, monkeypatch):
    from common.current_density_feedback_contract import validate_record
    paths = adapter_case(tmp_path, monkeypatch)
    m.run_adapter(**paths)
    previous_record = paths["record"].read_bytes()
    monkeypatch.setattr(m, "wout_jdotb", lambda w, s, h, *, geometry: np.zeros_like(s))

    def candidate(applied, destination, *args, **kwargs):
        destination.write_text("new spline candidate")
        return spline_evidence(np.linspace(.1, 1., 4))

    replace = Path.replace
    def fail_final_record(source, destination):
        if Path(destination) == paths["record"]:
            raise OSError("record publication failed")
        return replace(source, destination)

    monkeypatch.setattr(m, "_write_candidate", candidate)
    monkeypatch.setattr(Path, "replace", fail_final_record)
    with pytest.raises(OSError, match="record publication failed"):
        m.run_adapter(**paths)
    assert paths["candidate"].read_text() == "new spline candidate"
    assert paths["record"].read_bytes() == previous_record
    with pytest.raises(ValueError, match="Stale.*candidate_input"):
        validate_record(paths["record"])


def numpy_helpers():
    """Supply independent polynomial differentiation without importing VMEX."""
    def dds_matrix(ns, ds):
        matrix = np.zeros((ns, ns))
        for i in range(ns):
            start = max(0, min(i - 2, ns - 5))
            indices = np.arange(start, start + 5)
            offsets = (indices - i) * ds
            moments = np.array([offsets**power for power in range(5)])
            matrix[i, indices] = np.linalg.solve(moments, [0., 1., 0., 0., 0.])
        return matrix

    def current(kind, ac, knots, values, points):
        widths = np.diff(knots)
        integrals = np.r_[0., np.cumsum(.5 * (values[1:] + values[:-1]) * widths)]
        index = np.clip(np.searchsorted(knots, points, side="right") - 1, 0, len(knots) - 2)
        dx = np.asarray(points) - knots[index]
        return integrals[index] + values[index] * dx + .5 * np.diff(values)[index] / widths[index] * dx**2

    return SimpleNamespace(
        dds_matrix=dds_matrix, geometry=lambda w, s: SimpleNamespace(fsa_B2=np.full(len(s), 4.)),
        current=current, current_derivative=lambda kind, ac, knots, values, points: np.interp(points, knots, values),
        radial_grids=lambda ns: SimpleNamespace(s_half=np.r_[0., (np.arange(1, ns) - .5)/(ns - 1)]),
        dds_half=lambda values, ds: np.gradient(values, ds, edge_order=2),
        interp_half=lambda values, s, half: np.interp(s, half, values), jnp=np,
    )


@pytest.mark.parametrize("phi", [-2., 2.])
@pytest.mark.parametrize("pressure", [0., -1e5])
def test_enclosed_solve_with_pressure_and_signed_flux_without_vmex(phi, pressure):
    w = wout_fixture(phi=phi, slope=pressure)
    s = np.linspace(0, 1, w.ns)
    current = s**2 + s**3
    derivative = 2*s + 3*s**2
    measured = (4*derivative + m.MU0*pressure*current)/phi
    grid, solved = m.solve_enclosed_current(w, s[1:], measured[1:], numpy_helpers())
    _, q = m.pointwise_derivative(w, s[1:], measured[1:], numpy_helpers(),
                                  geometry=SimpleNamespace(fsa_B2=np.full(w.ns - 1, 4.)))
    assert_allclose(grid, s)
    assert_allclose(solved, current, atol=2e-14)
    assert_allclose(q, derivative, atol=2e-14)


def test_sign_changing_solve_without_vmex():
    s = np.linspace(0, 1, 9)
    derivative = s*(s-.6)
    expected = s**3/3 - .3*s**2
    _, current = m.solve_enclosed_current(wout_fixture(), s[1:], -2*derivative[1:], numpy_helpers())
    _, q = m.pointwise_derivative(wout_fixture(), s[1:], -2*derivative[1:], numpy_helpers(),
                                  geometry=SimpleNamespace(fsa_B2=np.full(8, 4.)))
    assert_allclose(current, expected, atol=1e-15)
    assert_allclose(q, derivative, atol=1e-15)


def test_pressure_stencil_matches_quadratic_half_mesh_profile():
    w = wout_fixture()
    half = (np.arange(1, w.ns) - .5)/(w.ns - 1)
    w.pres = np.r_[0., 1e5*(1-half**2)]
    expected_half = -2e5*half
    expected_half[0] = -1e5*(half[0]+half[1])
    expected_half[-1] = -1e5*(half[-1]+half[-2])
    expected = np.interp(np.linspace(0, 1, w.ns), half, expected_half)
    assert_allclose(m.pressure_gradient(w), expected, atol=1e-10)


def test_interpolation_starts_at_zero_axis_and_keeps_measured_edge():
    h = numpy_helpers()
    w = wout_fixture(slope=-1e5)
    surfaces = np.array([.2, .65, np.nextafter(1., 0.)])
    target = np.array([3., -1., 2.])
    h.geometry = lambda w, s: SimpleNamespace(fsa_B2=4 + s)
    full, current = m.solve_enclosed_current(w, surfaces, target, h)
    knots, q = m.pointwise_derivative(w, surfaces, target, h, geometry=h.geometry(w, surfaces))
    recovered = ((4 + surfaces)*q[1:] - m.MU0*1e5*np.interp(knots[1:], full, current))/w.phi[-1]
    assert_allclose(recovered, target, atol=1e-14)
    assert q[0] == 0.
    assert recovered[-1] == pytest.approx(2., abs=1e-14)
    assert knots[-1] == 1.
    assert surfaces[-1] == np.nextafter(1., 0.)
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        m.solve_enclosed_current(w, np.r_[0., surfaces], np.r_[999., target], h)


def test_pointwise_knots_do_not_cut_corners_in_measured_target():
    h = numpy_helpers()
    w = wout_fixture()
    surfaces = np.array([.06, .3, 1.])
    target = np.array([4., -2., 1.])
    knots, q = m.pointwise_derivative(w, surfaces, target, h, geometry=h.geometry(w, surfaces))
    assert_allclose(q, np.r_[0., -.5*target], atol=1e-15)
    full = np.linspace(0, 1, w.ns)
    mesh_q = -.5*np.interp(full, knots, np.r_[0., target])
    assert abs(np.interp(surfaces[0], full, mesh_q) - q[1]) > .5


@pytest.mark.parametrize("alpha", [1., .5])
@pytest.mark.parametrize("ncurr", [0, 1])
def test_candidate_relaxes_derivative_knots_without_vmex(tmp_path, monkeypatch, alpha, ncurr):
    h = numpy_helpers()
    inp = SimpleNamespace(ncurr=ncurr, pcurr_type="akima_spline_ip", ac=None, ac_aux_s=np.array([0., 1.]),
                          ac_aux_f=np.array([0., 2.]), curtor=3.)
    h.current = lambda kind, ac, grid, values, x: np.trapezoid(values, grid)*np.asarray(x)**2
    h.input_type = SimpleNamespace(from_file=lambda path: inp)
    monkeypatch.setattr(m, "validate_export", lambda *args: {})
    applied, candidate = tmp_path / "applied", tmp_path / "candidate"
    applied.write_text("&INDATA NCURR=0, PHIEDGE=-2 /\n")
    knots = np.linspace(0, 1, 9)
    previous = 6*knots if ncurr else np.full(9, 3.)
    expected = (1-alpha)*previous + alpha*2*knots
    expected[0] = 0.
    result = m._write_candidate(applied, candidate, wout_fixture(), (knots[1:], -4*knots[1:], np.full(8, 4.)),
                                {"relaxation": alpha, "abs_tol": 1e-10, "rel_tol": 1e-10}, h)
    assert_allclose(result["knots_dIds_A"], expected, atol=1e-14)
    assert result["curtor_A"] == pytest.approx(np.trapezoid(expected, knots))
    assert "PCURR_TYPE = 'akima_spline_ip'" in candidate.read_text()


def test_adapter_shares_measured_geometry_with_candidate(tmp_path, monkeypatch):
    paths = adapter_case(tmp_path, monkeypatch, prediction=12.)
    helpers = m.load_vmex_helpers()
    calls = []
    geometry = SimpleNamespace(fsa_B2=np.ones(4))
    def evaluate(wout, surfaces):
        calls.append(surfaces.copy())
        return geometry
    def candidate(applied, destination, *args, **kwargs):
        assert kwargs["geometry"] is geometry
        destination.write_text("new spline candidate")
        return spline_evidence(np.linspace(.1, 1., 4))
    helpers.geometry = evaluate
    monkeypatch.setattr(m, "_write_candidate", candidate)
    result = m.run_adapter(**paths)
    assert result["status"] == "continue"
    assert len(calls) == 1


@pytest.mark.parametrize("count", [100, 101])
def test_native_surface_count_respects_spline_limit(count):
    surfaces = np.linspace(.01, 1., count)
    helpers = numpy_helpers()
    args = (wout_fixture(), surfaces, np.ones(count), helpers)
    geometry = helpers.geometry(args[0], surfaces)
    if count == 100:
        knots, _ = m.pointwise_derivative(*args, geometry=geometry)
        assert len(knots) == 101
        assert_allclose(knots[1:], surfaces)
    else:
        with pytest.raises(ValueError, match="101 current spline knots"):
            m.pointwise_derivative(*args, geometry=geometry)


@pytest.mark.parametrize("phi", [-2., 2.])
def test_spline_pressure_consistency_without_vmex(phi):
    h = numpy_helpers()
    w = wout_fixture(phi=phi, slope=-1e5)
    surfaces = np.array([.015625, .25, .5625, 1.])
    exact_q = 1e5 * surfaces
    exact_i = .5 * surfaces * exact_q
    target = (4 * exact_q - m.MU0 * 1e5 * exact_i) / phi
    measured = (surfaces, target, np.full(len(surfaces), 9.))
    settings = {"abs_tol": 1e-10, "rel_tol": 1e-10}
    geometry = h.geometry(w, surfaces)
    knots, q = m.solve_spline_derivative(w, measured, settings, h, geometry=geometry)
    current = h.current("akima_spline_ip", None, knots, q, surfaces)
    predicted = (4 * q[1:] - m.MU0 * 1e5 * current) / phi
    error, threshold = m.compare_current(target, predicted, measured[2], settings)
    assert error <= .1 * threshold
    assert_allclose(q[1:], exact_q, rtol=0., atol=2e-6)
    assert q[0] == 0.


@pytest.mark.parametrize("phi", [-2., 2.])
def test_candidate_and_stopping_check_share_sampling_without_vmex(phi):
    h = numpy_helpers()
    h.geometry = lambda w, s: SimpleNamespace(fsa_B2=4 + 3 * s)
    w = wout_fixture(ns=17, phi=phi, slope=-1e5, curvature=-6e4)
    surfaces = np.array([.015625, .25, .5625, 1.])
    target = np.array([3e5, 2e5, -5e4, 1e4]) / phi
    measured = (surfaces, target, (4 + 3 * surfaces) * 1.0001)
    settings = {"abs_tol": 1e-10, "rel_tol": 1e-10}
    geometry = h.geometry(w, surfaces)
    knots, q = m.solve_spline_derivative(w, measured, settings, h, geometry=geometry)
    inp = SimpleNamespace(ncurr=1, pcurr_type="akima_spline_ip", ac=None, ac_aux_s=knots, ac_aux_f=q,
                          curtor=float(h.current("akima_spline_ip", None, knots, q, 1.)))
    predicted = m.prescribed_jdotb(inp, w, surfaces, h, geometry=geometry)
    residual, threshold = m.compare_current(target, predicted, measured[2], settings)
    assert residual <= .1 * threshold


@pytest.mark.parametrize("failure", ["nonfinite", "divergent"])
def test_spline_consistency_rejects_failed_iteration(failure):
    h = numpy_helpers()
    integral = h.current
    h.current = lambda *args: integral(*args) * (np.nan if failure == "nonfinite" else 1e6)
    w = wout_fixture(slope=-1e5)
    s = np.array([.1, .5, 1.])
    with pytest.raises(ValueError, match="finite|did not converge after 25 updates"):
        m.solve_spline_derivative(w, (s, np.array([1., 2., 3.]), np.full(3, 4.)),
                                  {"abs_tol": 1e-10, "rel_tol": 1e-10}, h, geometry=h.geometry(w, s))
