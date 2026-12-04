"""Current inversion and serialized profiles evaluated with the pinned VMEX."""

import importlib.metadata
import json
import logging
from pathlib import Path
import re
from types import SimpleNamespace
import tomllib

import numpy as np
from numpy.testing import assert_allclose
import pytest

from common.vmec_namelist import rewrite_current_profile
from tests.helpers.stage_import import load_stage_module

pytestmark = pytest.mark.stage_env
m = load_stage_module("stages/stage1-equilibrium/current_density_feedback.py")
ROOT = Path(__file__).resolve().parents[2]
STRICT_SETTINGS = {"abs_tol": 1e-10, "rel_tol": 1e-10, "relaxation": 1.}


@pytest.fixture(scope="module")
def helpers():
    h = m.load_vmex_helpers()
    provenance = json.loads(importlib.metadata.distribution("vmex").read_text("direct_url.json"))
    pin = tomllib.loads((ROOT / "stages/pixi.toml").read_text())["feature"]["vmex"]["pypi-dependencies"]["vmex"]["rev"]
    assert provenance["vcs_info"]["commit_id"] == pin
    return h


def synthetic_wout(ns=33, *, signgs=-1, phi=-2.0, quadratic=0.0, pressure_slope=0.0, pressure_curvature=0.0,
                   b2_slope=0.0):
    full = np.linspace(0.0, 1.0, ns)
    half = (np.arange(1, ns) - .5) / (ns - 1)
    current = 3 * half + quadratic * half**2
    w = SimpleNamespace(
        ns=ns, phi=phi * full, signgs=signgs, nfp=1, lasym=False,
        pres=np.r_[0., 1e5 + pressure_slope * half + pressure_curvature * half**3],
        buco=np.r_[0., signgs * m.MU0 / (2 * np.pi) * current],
        bvco=np.full(ns, 5.), iotas=np.full(ns, .4), xm_nyq=np.array([0.]),
        xn_nyq=np.array([0.]), bmnc=np.r_[2., 2. + b2_slope * half][:, None], gmnc=np.ones((ns, 1)),
    )
    w.ctor = signgs * 2 * np.pi / m.MU0 * (1.5 * w.buco[-1] - .5 * w.buco[-2])
    return w


def test_private_helpers_and_precision(helpers):
    import jax
    assert jax.config.jax_enable_x64
    assert helpers.dds_matrix.__module__ == "vmex.core.bootstrap"
    assert helpers.current.__module__ == "vmex.core.profiles"


def test_current_derivative_matches_vmex_evaluators_including_the_edge(helpers):
    from vmex.core.profiles import evaluate_profile
    knots = (np.arange(9)/8)**2
    values = np.array([0., 7e4, 1e5, 1e5, 8e4, -6e4, -4e4, 2e4, 2e3])
    s = np.r_[knots[1:], [.03, .2, .7, .99]]
    assert_allclose(helpers.current_derivative("akima_spline_ip", np.zeros(21), knots, values, s),
                    evaluate_profile("akima_spline", None, knots, values, s), rtol=1e-13, atol=0.)
    ac = np.zeros(21)
    ac[:3] = [1e5, -5e4, 2e4]
    assert_allclose(helpers.current_derivative("power_series", ac, None, None, s),
                    evaluate_profile("power_series", ac, None, None, s), rtol=1e-13, atol=0.)


@pytest.mark.parametrize("profile", [
    "PCURR_TYPE='two_power', AC=1e5,2,1.5", "PCURR_TYPE='gauss_trunc', AC=1e5,.4",
    "PCURR_TYPE='power_series', AC=1e5,-5e4,2e4", "PCURR_TYPE='akima_spline_ip', AC_AUX_S=0,.25,1, AC_AUX_F=0,1e5,-3e4",
])
def test_prescribed_profile_supports_quadrature_integrated_kinds(helpers, tmp_path, profile):
    path = tmp_path / "input"
    path.write_text(f"&INDATA NCURR=1, {profile}, CURTOR=7e4 /")
    inp = helpers.input_type.from_file(path)
    s = np.array([.015625, .3, .7, .95, 1.])
    current, derivative = m.prescribed_profile(inp, s, helpers)
    assert current.shape == derivative.shape == s.shape
    assert current[-1] == pytest.approx(7e4, rel=1e-14)
    def scaled(points):
        shape = (inp.pcurr_type, inp.ac, inp.ac_aux_s, inp.ac_aux_f)
        return 7e4 / float(np.reshape(np.asarray(helpers.current(*shape, 1.)), ())) * np.asarray(helpers.current(*shape, points))
    step = 1e-6
    central = (scaled(s[:-1] + step) - scaled(s[:-1] - step)) / (2 * step)
    edge = (3 * scaled(1.) - 4 * scaled(1. - step) + scaled(1. - 2 * step)) / (2 * step)
    assert_allclose(derivative, np.r_[central, edge], rtol=1e-7, atol=1e-6 * np.max(np.abs(derivative)))
    assert_allclose(m.applied_derivative(inp, synthetic_wout(), s, helpers), derivative, rtol=0., atol=0.)


def test_missing_private_helper_fails_at_import_boundary(helpers, monkeypatch):
    import vmex.core.bootstrap as bootstrap
    monkeypatch.delattr(bootstrap, "_picard_dds_matrix")
    with pytest.raises(RuntimeError, match="pinned Stage 1 VMEX"):
        m.load_vmex_helpers()


def test_manufactured_enclosed_solve_and_pointwise_derivative(helpers):
    phi, pressure = -2., -1e5
    w = synthetic_wout(phi=phi, pressure_slope=pressure)
    s = np.linspace(0, 1, w.ns)
    current = s**2 + s**3
    derivative = 2*s + 3*s**2
    target = (4*derivative + m.MU0*pressure*current)/phi
    _, solved = m.solve_enclosed_current(w, s[1:], target[1:], helpers)
    _, q = m.pointwise_derivative(w, s[1:], target[1:], helpers, geometry=helpers.geometry(w, s[1:]))
    assert_allclose(solved, current, atol=2e-13)
    assert_allclose(q, derivative, atol=2e-14)


@pytest.mark.parametrize("failure", ["rank", "nonfinite", "linear", "b2"])
def test_enclosed_solve_failures(helpers, monkeypatch, failure):
    from copy import copy
    h = copy(helpers)
    if failure == "rank":
        h.dds_matrix = lambda ns, ds: np.zeros((ns, ns))
    elif failure == "nonfinite":
        h.dds_matrix = lambda ns, ds: np.full((ns, ns), np.nan)
    elif failure == "linear":
        def fail(*args):
            raise np.linalg.LinAlgError("failed")
        monkeypatch.setattr(np.linalg, "solve", fail)
    else:
        h.geometry = lambda w, s: SimpleNamespace(fsa_B2=-np.ones(len(s)))
    with pytest.raises(ValueError, match="rank-deficient|nonfinite|linear solve|positive B2"):
        m.solve_enclosed_current(synthetic_wout(), [.2, 1.], [1., 2.], h)


def write_spline(path, knots, derivative, helpers):
    curtor = float(helpers.current("akima_spline_ip", np.zeros(21), knots, derivative, 1.))
    path.write_text(rewrite_current_profile("&INDATA PHIEDGE=-2, AM=1, AI=.4 /", knots, derivative, curtor))
    return curtor


@pytest.mark.parametrize("values", [
    [0., 1., 2., 3., 4.], [0., -1., -2., -3., -4.], [0., -2., 1., 3., 1.],
    [0., 1e-30, 2e-30, 3e-30, 4e-30], [0.] * 5,
])
@pytest.mark.parametrize("signgs", [-1, 1])
def test_serialized_spline_profiles(helpers, tmp_path, values, signgs):
    knots = np.linspace(0, 1, 5)
    derivative = np.array(values)
    path = tmp_path / "input"
    curtor = write_spline(path, knots, derivative, helpers)
    w = synthetic_wout(signgs=signgs)
    result = m.validate_export(path, w, knots, derivative, curtor, helpers)
    assert result["normalization_error_A"] <= result["normalization_bound_A"]
    inp = helpers.input_type.from_file(path)
    current, q = m.prescribed_profile(inp, knots, helpers)
    assert_allclose(q, derivative, rtol=1e-13, atol=0.)
    assert current[0] == 0.
    assert current[-1] == pytest.approx(curtor)


def test_candidate_uses_sparse_pointwise_knots_and_exact_spline_integral(helpers, tmp_path):
    w = synthetic_wout(151)
    surfaces = (np.arange(1, 9)/8)**2
    target = np.array([2., 4., 3., 1., .5, -.2, -.3, -.1])
    applied, candidate = tmp_path / "applied", tmp_path / "candidate"
    applied.write_text("&INDATA NCURR=0, PHIEDGE=-2 /")
    result = m._write_candidate(applied, candidate, w, (surfaces, target, np.full(8, 4.)),
                                STRICT_SETTINGS, helpers)
    knots = np.r_[0., surfaces]
    q = np.r_[0., -.5*target]
    assert result["knots_s"] == knots.tolist()
    assert_allclose(result["knots_dIds_A"], q, atol=1e-14)
    assert len(result["knots_s"]) == 9
    integral = float(helpers.current("akima_spline_ip", np.zeros(21), knots, q, 1.))
    assert result["curtor_A"] == pytest.approx(integral, rel=1e-14)
    assert abs(result["curtor_A"] - np.trapezoid(q, knots)) > 1e-3


def test_relaxation_derivative_follows_the_prescribed_profile_or_the_realized_current(helpers, tmp_path):
    path = tmp_path / "input"
    w = synthetic_wout()
    s = np.linspace(.1, 1, 9)
    path.write_text("&INDATA NCURR=1, PCURR_TYPE='power_series', AC=100, CURTOR=100 /")
    assert_allclose(m.applied_derivative(helpers.input_type.from_file(path), w, s, helpers), 100., rtol=1e-14)
    path.write_text("&INDATA NCURR=0, PCURR_TYPE='power_series', AC=100, CURTOR=100 /")
    assert_allclose(m.applied_derivative(helpers.input_type.from_file(path), w, s, helpers), 3., atol=1e-13)


@pytest.mark.parametrize("ncurr", [0, 1])
def test_every_input_kind_uses_one_force_balance_with_shared_pressure_sampling(helpers, tmp_path, monkeypatch, ncurr):
    from copy import copy
    h = copy(helpers)
    w = synthetic_wout(pressure_slope=-4e4, pressure_curvature=-6e4)
    surfaces = np.array([.015625, .25, .6, 1.])
    expected = (4*3 + m.MU0*m._surface_pressure_gradient(w, surfaces)*3*surfaces)/w.phi[-1]
    paths = adapter_paths(tmp_path)
    paths["applied_input"].write_text(f"&INDATA NCURR={ncurr}, PCURR_TYPE='power_series', AC=3, CURTOR=3, PHIEDGE=-2 /")
    h.read_wout = lambda path: w
    monkeypatch.setattr(m, "load_vmex_helpers", lambda: h)
    monkeypatch.setattr(m, "read_current", lambda *args: (surfaces, expected, np.full(4, 4.)))
    result = m.run_adapter(**paths)
    assert result["current_evaluation"] == ("prescribed_profile" if ncurr else "wout_half_mesh")
    assert result["status"] == "converged"
    assert ("realized_current_error" in result) == bool(ncurr)


def test_zero_target_from_nonzero_current(helpers, tmp_path):
    w = synthetic_wout()
    applied, candidate = tmp_path / "applied", tmp_path / "candidate"
    write_spline(applied, np.array([0., 1.]), np.array([0., 3.]), helpers)
    result = m._write_candidate(applied, candidate, w, (np.array([.2, 1.]), np.zeros(2), np.full(2, 4.)),
                                STRICT_SETTINGS, helpers)
    assert result["knots_dIds_A"] == [0., 0., 0.]
    assert result["curtor_A"] == 0.


def adapter_paths(tmp_path):
    paths = {name: tmp_path/name for name in ("aggregate", "wout", "applied_input", "boozer", "candidate", "record", "settings_path")}
    for name, path in paths.items():
        path.write_text(name)
    inputs = {}
    for name in ("common_config", "dkx_config", "effective_config"):
        path = tmp_path/name
        path.write_text(name)
        inputs[name] = str(path)
    paths["settings_path"].write_text(json.dumps(dict(settings=dict(enabled=True, abs_tol=1e-10, rel_tol=0.), inputs=inputs)))
    return paths


@pytest.mark.parametrize("phi,signgs,pressure", [(-2., -1, 0.), (2., 1, -1e5)])
def test_stopping_uses_realized_spline_at_inner_surface(helpers, tmp_path, monkeypatch, phi, signgs, pressure):
    from copy import copy
    h = copy(helpers)
    w = synthetic_wout(9, phi=phi, signgs=signgs, pressure_slope=pressure)
    half = np.asarray(helpers.radial_grids(w.ns).s_half)[1:]
    w.buco = np.r_[0., signgs*m.MU0/(2*np.pi)*1.5*half**2]
    w.ctor = 1.5*(1.5*half[-1]**2 - .5*half[-2]**2)
    surfaces = np.array([.015625, .25, 1.])
    expected = (4*3*surfaces + m.MU0*pressure*1.5*surfaces**2)/phi
    old = np.asarray(helpers.jdotb(w, surfaces, geom=helpers.geometry(w, surfaces)))
    assert abs(old[0]-expected[0]) > .1
    paths = adapter_paths(tmp_path)
    write_spline(paths["applied_input"], np.r_[0., surfaces], 3*np.r_[0., surfaces], helpers)
    paths["applied_input"].write_text(paths["applied_input"].read_text().replace("PHIEDGE=-2", f"PHIEDGE={phi}"))
    h.read_wout = lambda path: w
    lane_inputs = []
    def lane(wout, s, geom):
        lane_inputs.append(wout)
        return helpers.jdotb(wout, s, geom=geom)
    h.jdotb = lane
    monkeypatch.setattr(m, "load_vmex_helpers", lambda: h)
    monkeypatch.setattr(m, "read_current", lambda *args: (surfaces, expected, np.full(3, 4.)))
    result = m.run_adapter(**paths)
    # The half-mesh lane may see only the realization difference, never the equilibrium itself.
    assert [wout is w for wout in lane_inputs] == [False]
    assert np.max(np.abs(lane_inputs[0].buco)) < 1e-15
    assert result["current_evaluation"] == "prescribed_profile"
    assert result["status"] == "converged"
    assert paths["candidate"].read_bytes() == paths["applied_input"].read_bytes()
    intended = m.serialized_current(helpers.input_type.from_file(paths["applied_input"]), w, h)[1]
    assert 5e-7 < m._current_bound(intended)
    w.buco[4] += signgs*m.MU0/(2*np.pi)*5e-7
    with pytest.raises(ValueError, match="beyond the applied profile"):
        m.run_adapter(**paths)
    w.buco *= 1.01
    with pytest.raises(ValueError, match="does not realize the applied current"):
        m.run_adapter(**paths)


def test_realized_current_density_bound_is_exact_for_a_sawtooth_perturbation(helpers, tmp_path):
    from copy import copy
    w = synthetic_wout(33, pressure_slope=-1e5)
    half = np.asarray(helpers.radial_grids(w.ns).s_half)[1:]
    w.buco = np.r_[0., w.signgs*m.MU0/(2*np.pi)*1.5*half**2]
    path = tmp_path/"input"
    write_spline(path, np.array([0., .25, 1.]), np.array([0., .75, 3.]), helpers)
    inp = helpers.input_type.from_file(path)
    surfaces = np.array([.015625, .25, 1.])
    measured = (surfaces, np.ones(3), np.full(3, 4.))
    settings = {"abs_tol": 1e-3, "rel_tol": 0.}
    geometry = helpers.geometry(w, surfaces)
    clean = m.validate_realized_current_density(inp, w, measured, settings, helpers, geometry=geometry)
    assert clean["realized_current_error"] < 1e-12
    assert clean["realized_current_bound"] == pytest.approx(1e-4)
    # Half point 7 sits just inside the s=0.25 surface, so a sawtooth starting there is visible to the lane.
    delta = np.zeros(w.ns - 1)
    delta[7:13] = (-1.)**np.arange(6)
    unit = copy(w)
    unit.buco = np.r_[0., w.signgs*m.MU0/(2*np.pi)*delta]
    unit_error = float(np.max(np.abs(np.asarray(helpers.jdotb(unit, surfaces, geom=geometry)))/2.))
    assert unit_error > 0.
    for factor in (.99, 1.01):
        view = copy(w)
        view.buco = w.buco + np.r_[0., w.signgs*m.MU0/(2*np.pi)*factor*1e-4/unit_error*delta]
        if factor < 1.:
            result = m.validate_realized_current_density(inp, view, measured, settings, helpers, geometry=geometry)
            assert result["realized_current_error"] == pytest.approx(factor*1e-4, rel=1e-9)
        else:
            with pytest.raises(ValueError, match="beyond the applied profile"):
                m.validate_realized_current_density(inp, view, measured, settings, helpers, geometry=geometry)


@pytest.mark.parametrize("phi,signgs", [(-2., -1), (2., 1)])
def test_spline_stopping_includes_normalization_pressure_and_signed_flux(helpers, tmp_path, phi, signgs):
    path = tmp_path / "input"
    path.write_text("&INDATA NCURR=1, PCURR_TYPE='akima_spline_ip', AC_AUX_S=0,.5,1, AC_AUX_F=0,1.5,3, CURTOR=3 /")
    w = synthetic_wout(phi=phi, signgs=signgs, pressure_slope=-1e5)
    s = np.array([.01, .2, .7, 1.])
    result = m.prescribed_jdotb(helpers.input_type.from_file(path), w, s, helpers, geometry=helpers.geometry(w, s))
    assert_allclose(result, (4*6*s - m.MU0*1e5*3*s**2)/phi, rtol=1e-13)


def test_invalid_serialization_preserves_outputs(helpers, tmp_path, monkeypatch):
    from copy import copy
    h = copy(helpers)
    h.read_wout = lambda path: synthetic_wout()
    original_flux = h.flux_profiles
    def corrupt(*args, **kwargs):
        result = original_flux(*args, **kwargs)
        result["icurv"] = result["icurv"] * 2
        return result
    h.flux_profiles = corrupt
    monkeypatch.setattr(m, "load_vmex_helpers", lambda: h)
    monkeypatch.setattr(m, "read_current", lambda *a: (np.array([.125, .5, 1.]), np.ones(3), np.full(3, 4.)))
    paths = adapter_paths(tmp_path)
    paths["applied_input"].write_text("&INDATA NCURR=0, PHIEDGE=-2 /")
    with pytest.raises(ValueError, match="normalization failed"):
        m.run_adapter(**paths)
    assert paths["candidate"].read_text() == "candidate"
    assert paths["record"].read_text() == "record"


@pytest.mark.parametrize("change", ["knots", "curtor", "integral"])
def test_export_rejects_serialized_changes(helpers, tmp_path, change):
    path = tmp_path / "input"
    knots, derivative = np.array([0., .5, 1.]), np.array([0., 1.5, 3.])
    curtor = write_spline(path, knots, derivative, helpers)
    if change == "knots":
        derivative[1] += 1.
    elif change == "curtor":
        curtor += 1.
    else:
        curtor += 1.
        path.write_text(rewrite_current_profile(path.read_text(), knots, derivative, curtor))
    with pytest.raises(ValueError, match="Serialized derivative knots|CURTOR must equal"):
        m.validate_export(path, synthetic_wout(), knots, derivative, curtor, helpers)


def test_zero_current_shape_and_unnormalizable_input(helpers, tmp_path):
    path = tmp_path / "input"
    s = np.array([0., .2, 1.])
    path.write_text("&INDATA NCURR=1, PCURR_TYPE='akima_spline_ip', AC_AUX_S=0,1, AC_AUX_F=0,3, CURTOR=0 /")
    current, derivative = m.prescribed_profile(helpers.input_type.from_file(path), s, helpers)
    assert_allclose(current, 0.)
    assert_allclose(derivative, 0.)
    path.write_text("&INDATA NCURR=1, PCURR_TYPE='akima_spline_ip', AC_AUX_S=0,1, AC_AUX_F=0,0, CURTOR=1 /")
    with pytest.raises(ValueError, match="cannot be normalized"):
        m.prescribed_profile(helpers.input_type.from_file(path), s, helpers)


@pytest.mark.parametrize("phi", [-2., 2.])
@pytest.mark.parametrize("sign_changing", [False, True])
def test_exported_candidate_closes_finite_pressure_target(helpers, tmp_path, phi, sign_changing):
    w = synthetic_wout(50, phi=phi, pressure_slope=-1e5)
    surfaces = (np.arange(1, 9)/8)**2
    knots = np.r_[0., surfaces]
    expected_q = np.sign(phi) * np.array([0., 7e4, 1e5, 1e5, 8e4, 6e4, 4e4, 2e4, 2e3])
    if sign_changing:
        expected_q[5:] *= -1
    expected_i = np.asarray(helpers.current("akima_spline_ip", np.zeros(21), knots, expected_q, surfaces))
    target = (4*expected_q[1:] - m.MU0*1e5*expected_i)/phi
    b2 = np.full(8, 4.)
    geometry = helpers.geometry(w, surfaces)
    _, initial_q = m.pointwise_derivative(w, surfaces, target, helpers, geometry=geometry)
    initial_i = np.asarray(helpers.current("akima_spline_ip", np.zeros(21), knots, initial_q, surfaces))
    initial_j = (4*initial_q[1:] - m.MU0*1e5*initial_i)/phi
    error, threshold = m.compare_current(target, initial_j, b2, STRICT_SETTINGS)
    assert error > threshold
    applied, candidate = tmp_path/"applied", tmp_path/"candidate"
    applied.write_text(f"&INDATA NCURR=0, PHIEDGE={phi} /")
    result = m._write_candidate(applied, candidate, w, (surfaces, target, b2), STRICT_SETTINGS, helpers)
    parsed = helpers.input_type.from_file(candidate)
    predicted = m.prescribed_jdotb(parsed, w, surfaces, helpers, geometry=geometry)
    error, threshold = m.compare_current(target, predicted, b2, STRICT_SETTINGS)
    assert error <= .1*threshold
    assert result["knots_s"] == knots.tolist()
    assert result["knots_dIds_A"][0] == 0.
    assert_allclose(result["knots_dIds_A"], expected_q, rtol=0., atol=2e-5)


@pytest.mark.parametrize("phi", [-2., 2.])
def test_exported_candidate_matches_stopping_check_with_varying_b2_and_curved_pressure(
        helpers, tmp_path, caplog, phi):
    w = synthetic_wout(200, phi=phi, pressure_slope=-4e4, pressure_curvature=-6e4, b2_slope=1.5)
    surfaces = (np.arange(1, 9)/8)**2
    target = np.array([3e5, 4e5, 3.5e5, 2e5, 1e5, 4e4, -2e4, -1e4]) / phi
    b2_dkx = (2 + 1.5*surfaces)**2 * (1 + 1e-4*surfaces)
    geometry = helpers.geometry(w, surfaces)
    assert np.ptp(np.asarray(geometry.fsa_B2)) > 1.
    applied, candidate = tmp_path/"applied", tmp_path/"candidate"
    applied.write_text(f"&INDATA NCURR=0, PHIEDGE={phi} /")
    with caplog.at_level(logging.INFO):
        m._write_candidate(applied, candidate, w, (surfaces, target, b2_dkx), STRICT_SETTINGS, helpers)
    parsed = helpers.input_type.from_file(candidate)
    predicted = m.prescribed_jdotb(parsed, w, surfaces, helpers, geometry=geometry)
    residual, threshold = m.compare_current(target, predicted, b2_dkx, STRICT_SETTINGS)
    assert residual <= .1*threshold
    logged = float(re.search(r"consistency reached (\S+) A/m²", caplog.text).group(1))
    assert residual == pytest.approx(logged, rel=1e-5, abs=1e-8)
