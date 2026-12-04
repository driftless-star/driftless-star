"""Convert measured DKX current into the next VMEX current-derivative input."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h5py
import numpy as np
from numpy.typing import ArrayLike

from common.atomic_output import atomic_output_path
from common.current_density_feedback_contract import CURRENT_EDGE_TOL, artifact, build_record, resolve_settings, validate_record
from common.dkx_current import CURRENT_FIELDS, check_current
from common.vmec_namelist import rewrite_current_profile

MU0 = 4.0e-7 * np.pi
EXPORT_ABS_TOL = 1.0e-8
EXPORT_REL_TOL = 1.0e-6
MAX_SPLINE_UPDATES = 25
logger = logging.getLogger(__name__)


def load_vmex_helpers() -> SimpleNamespace:
    """Keep the pinned private collocation and half-mesh dependencies behind one import boundary.

    Returns
    -------
    SimpleNamespace
        VMEX geometry, profile, input, collocation, and half-mesh helpers with float64 enabled, plus the
        profile derivative by automatic differentiation.
    """
    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        from vmex.core.bootstrap import (
            _dds_half, _interp_half_grid, _picard_dds_matrix, redl_geometry_from_wout, vmec_j_dot_B_from_wout,
        )
        from vmex.core.input import VmecInput
        from vmex.core.profiles import current
        from vmex.core.setup import flux_profiles, radial_grids
        from vmex.core.wout import read_wout
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "Current density feedback requires the pinned Stage 1 VMEX image and bootstrap helpers"
        ) from exc

    def current_derivative(kind: str, ac: Any, aux_s: Any, aux_f: Any, s: ArrayLike) -> Any:
        # VMEX clamps s to [0, 1] inside every profile and JAX splits a clamp's gradient at the
        # boundary, so differentiate just inside the edge. Quadrature-integrated kinds return a
        # one-element array for a scalar coordinate, so reshape to the scalar that grad requires.
        inside = jnp.minimum(jnp.asarray(s, dtype=jnp.float64), np.nextafter(1.0, 0.0))
        return jax.vmap(jax.grad(lambda x: jnp.reshape(current(kind, ac, aux_s, aux_f, x), ())))(inside)

    return SimpleNamespace(
        jnp=jnp, dds_half=_dds_half, interp_half=_interp_half_grid, dds_matrix=_picard_dds_matrix,
        geometry=redl_geometry_from_wout, jdotb=vmec_j_dot_B_from_wout, input_type=VmecInput,
        current=current, current_derivative=current_derivative, flux_profiles=flux_profiles,
        radial_grids=radial_grids, read_wout=read_wout,
    )


def _vector(value: ArrayLike, name: str, *, size: int | None = None) -> np.ndarray:
    values = np.asarray(value, dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)) or (size is not None and values.size != size):
        raise ValueError(f"{name} must be a finite 1-D array" + (f" of length {size}" if size else ""))
    return values


def read_current(path: Path, wout_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read native measured surfaces and verify their equilibrium and SI contract.

    Parameters
    ----------
    path, wout_path : Path
        Stage 3 aggregate and the equilibrium against which it was calculated.

    Returns
    -------
    tuple of ndarray
        Native normalized flux, JdotB in A T/m², and B2 in T².
    """
    with h5py.File(path, "r") as h5:
        group = h5.get("current")
        if group is None:
            raise ValueError("Stage 3 current contract is missing or incompatible. Regenerate Stage 3.")
        data = {key: group[key][:] if key in group else None for key in CURRENT_FIELDS}
        errors = check_current(data, dict(group.attrs), wout_sha256=artifact(wout_path)["sha256"])
        if errors:
            raise ValueError("Invalid Stage 3 current. " + "; ".join(errors))
    s = data["s"]
    if s.size < 2:
        raise ValueError("Current density feedback requires at least two measured current surfaces")
    if s[0] <= 0.0:
        raise ValueError(
            "Current density feedback requires measured surfaces with s > 0. The axis current is zero by construction."
        )
    if abs(s[-1] - 1.0) > CURRENT_EDGE_TOL:
        raise ValueError(
            f"Current density feedback requires measured edge coverage at s=1 within {CURRENT_EDGE_TOL:g}, "
            f"but the last measured surface is s={s[-1]:.16g}. Edge extrapolation is unsupported."
        )
    return s, data["JdotB"], data["B2"]


def validate_mapping(inp: Any, wout: Any) -> None:
    """Restrict feedback to the standard normalized toroidal-flux mesh.

    Parameters
    ----------
    inp, wout : VMEX objects
        Applied input and its equilibrium.
    """
    aphi = _vector(inp.aphi, "APHI")
    if aphi.size == 0 or aphi[0] != 1.0 or np.any(aphi[1:] != 0.0) or float(inp.bloat) != 1.0:
        raise ValueError("Current density feedback supports only standard APHI=(1,0,...) and BLOAT=1")
    ns = int(wout.ns)
    if ns < 5:
        raise ValueError("Current inversion requires a WOUT radial mesh with ns >= 5")
    s = np.linspace(0.0, 1.0, ns)
    phi = _vector(wout.phi, "WOUT phi", size=ns)
    if phi[-1] == 0 or not np.allclose(phi / phi[-1], s, rtol=1e-11, atol=1e-13):
        raise ValueError("WOUT phi must describe the standard signed toroidal-flux mesh")
    if float(wout.signgs) not in (-1.0, 1.0):
        raise ValueError("WOUT signgs must be -1 or 1")
    _vector(wout.pres, "WOUT pres", size=ns)
    _vector(wout.buco, "WOUT buco", size=ns)


def linear_extrapolate(x: ArrayLike, xp: ArrayLike, fp: ArrayLike) -> np.ndarray:
    """Interpolate linearly, extending the first and last measured slopes.

    Parameters
    ----------
    x : array-like
        Evaluation coordinates.
    xp, fp : array-like
        Strictly increasing sample coordinates and corresponding values.

    Returns
    -------
    ndarray
        Interpolated or extrapolated values at x.
    """
    x, xp, fp = np.asarray(x), np.asarray(xp), np.asarray(fp)
    index = np.clip(np.searchsorted(xp, x, side="left"), 1, len(xp) - 1)
    fraction = (x - xp[index - 1]) / (xp[index] - xp[index - 1])
    return fp[index - 1] + fraction * (fp[index] - fp[index - 1])


def enclosed_from_wout(wout: Any, surfaces: ArrayLike) -> np.ndarray:
    """Recover physical enclosed current, including VMEX's half-mesh edge extrapolation.

    Parameters
    ----------
    wout : VMEX WOUT object
        Equilibrium carrying buco and the Jacobian sign.
    surfaces : array-like
        Normalized toroidal flux coordinates at which to evaluate current.

    Returns
    -------
    ndarray
        Enclosed toroidal current in amperes, with I(0)=0.
    """
    ns = int(wout.ns)
    half = (np.arange(1, ns) - 0.5) / (ns - 1)
    values = float(wout.signgs) * 2.0 * np.pi / MU0 * _vector(wout.buco, "WOUT buco", size=ns)[1:]
    current = linear_extrapolate(surfaces, half, values)
    return np.where(np.asarray(surfaces) == 0.0, 0.0, current)


def pressure_gradient(wout: Any) -> np.ndarray:
    """Reproduce the pressure stencil in pinned self_consistent_bootstrap."""
    ns = int(wout.ns)
    s = np.linspace(0.0, 1.0, ns)
    ds = s[1] - s[0]
    pres = _vector(wout.pres, "WOUT pres", size=ns)[1:]
    dp_half = np.empty_like(pres)
    dp_half[1:-1] = (pres[2:] - pres[:-2]) / (2 * ds)
    dp_half[0] = (pres[1] - pres[0]) / ds
    dp_half[-1] = (pres[-1] - pres[-2]) / ds
    return np.interp(s, s[1:] - 0.5 * ds, dp_half)


def _surface_pressure_gradient(wout: Any, surfaces: ArrayLike) -> np.ndarray:
    """Interpolate the full-mesh pressure gradient onto the given surfaces."""
    return np.interp(surfaces, np.linspace(0.0, 1.0, int(wout.ns)), pressure_gradient(wout))


def _identity_jdotb(b2: ArrayLike, derivative: ArrayLike, dp: ArrayLike, current: ArrayLike, phi: float) -> np.ndarray:
    """Evaluate <J.B> = (<B²> I' + mu0 p' I) / Phi_edge."""
    return (b2 * derivative + MU0 * dp * current) / phi


def _identity_derivative(b2: ArrayLike, jdotb: ArrayLike, dp: ArrayLike, current: ArrayLike, phi: float) -> np.ndarray:
    """Invert the same identity for I' at fixed I."""
    return (phi * jdotb - MU0 * dp * current) / b2


def _surface_b2(geometry: Any, surfaces: ArrayLike) -> np.ndarray:
    """Return positive VMEX <B²> at the measured surfaces."""
    b2 = _vector(geometry.fsa_B2, "VMEX geometry B2", size=len(surfaces))
    if np.any(b2 <= 0):
        raise ValueError("VMEX current geometry requires positive B2")
    return b2


def solve_enclosed_current(
    wout: Any, measured_s: ArrayLike, measured_jdotb: ArrayLike, helpers: SimpleNamespace, *, geometry: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve enclosed current from the measured current and equilibrium geometry."""
    ns = int(wout.ns)
    if ns < 5:
        raise ValueError("Current inversion requires ns >= 5")
    surfaces = _vector(measured_s, "Measured surfaces")
    target = _vector(measured_jdotb, "Measured JdotB", size=len(surfaces))
    if (len(surfaces) < 2 or surfaces[0] <= 0 or np.any(np.diff(surfaces) <= 0)
            or abs(surfaces[-1] - 1.0) > CURRENT_EDGE_TOL):
        raise ValueError("Current inversion requires ordered surfaces in (0, 1] with measured edge coverage")
    s = np.linspace(0.0, 1.0, ns)
    grid = np.r_[0.0, surfaces]
    grid[-1] = 1.0
    jdotb = np.interp(s, grid, np.r_[0.0, target])
    if geometry is None:
        geometry = helpers.geometry(wout, surfaces)
    b2 = np.interp(s, surfaces, _surface_b2(geometry, surfaces))
    dp = pressure_gradient(wout)
    dds = np.asarray(helpers.dds_matrix(ns, s[1] - s[0]), dtype=float)
    matrix = b2[:, None] * dds + np.diag(MU0 * dp)
    rhs = float(np.asarray(wout.phi)[-1]) * jdotb
    matrix[0, :] = 0.0
    matrix[0, 0] = 1.0
    rhs[0] = 0.0
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(rhs)):
        raise ValueError("Current inversion contains nonfinite values")
    if np.linalg.matrix_rank(matrix) != ns:
        raise ValueError(f"Current inversion has a rank-deficient matrix, ns={ns}")
    try:
        current = np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"Current inversion linear solve failed, ns={ns}") from exc
    current = _vector(current, "Solved enclosed current", size=ns)
    current[0] = 0.0
    return s, current


def pointwise_derivative(wout: Any, surfaces: np.ndarray, jdotb: np.ndarray,
                         helpers: SimpleNamespace, *, geometry: Any) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate force balance at the native surfaces without resampling the target."""
    full, enclosed = solve_enclosed_current(wout, surfaces, jdotb, helpers, geometry=geometry)
    knots = np.r_[0.0, surfaces]
    knots[-1] = 1.0
    if len(knots) > 101:
        raise ValueError("VMEX accepts at most 101 current spline knots including the axis")
    dp = _surface_pressure_gradient(wout, knots[1:])
    current = np.interp(knots[1:], full, enclosed)
    derivative = _identity_derivative(np.asarray(geometry.fsa_B2), np.asarray(jdotb, dtype=float), dp, current,
                                      float(wout.phi[-1]))
    return knots, _vector(np.r_[0.0, derivative], "Pointwise derivative", size=len(knots))


def solve_spline_derivative(wout: Any, measured: tuple, settings: dict, helpers: SimpleNamespace,
                            *, geometry: Any) -> tuple[np.ndarray, np.ndarray]:
    """Make the native derivative knots consistent with their own spline integral."""
    surfaces, target, measured_b2 = measured
    knots, derivative = pointwise_derivative(wout, surfaces, target, helpers, geometry=geometry)
    b2 = np.asarray(geometry.fsa_B2)
    dp = _surface_pressure_gradient(wout, knots[1:])
    phi = float(wout.phi[-1])
    for update in range(MAX_SPLINE_UPDATES + 1):
        current = _vector(helpers.current("akima_spline_ip", np.zeros(21), knots, derivative, knots[1:]),
                          "Spline enclosed current", size=len(target))
        predicted = _identity_jdotb(b2, derivative[1:], dp, current, phi)
        if not np.all(np.isfinite(predicted)):
            raise ValueError("Current spline consistency returned a nonfinite residual")
        residual, threshold = compare_current(target, predicted, measured_b2, settings)
        bound = 0.1 * threshold
        if residual <= bound:
            logger.info("Current spline consistency reached %.6g A/m² after %d updates, bound %.6g A/m²",
                        residual, update, bound)
            return knots, derivative
        if update < MAX_SPLINE_UPDATES:
            derivative = _vector(np.r_[0., _identity_derivative(b2, target, dp, current, phi)],
                                 "Consistent spline derivative", size=len(knots))
    raise ValueError(
        f"Current spline consistency did not converge after {MAX_SPLINE_UPDATES} updates, "
        f"residual {residual:.6g} A/m² exceeds {bound:.6g} A/m²"
    )


def prescribed_profile(inp: Any, surfaces: np.ndarray, helpers: SimpleNamespace) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate physical enclosed current and its derivative from a normalized NCURR=1 input.

    Parameters
    ----------
    inp : VMEX input
        Applied input with ``NCURR=1`` and any ``PCURR_TYPE``.
    surfaces : ndarray
        Normalized toroidal flux coordinates at which to evaluate the profile.
    helpers : SimpleNamespace
        Pinned VMEX profile evaluator and its derivative.

    Returns
    -------
    tuple of ndarray
        Enclosed current in amperes and dI/ds in amperes, scaled to ``CURTOR`` as VMEX scales them.
    """
    if int(inp.ncurr) != 1:
        raise ValueError("Prescribed current evaluation requires NCURR=1")
    curtor = float(inp.curtor)
    if not np.isfinite(curtor):
        raise ValueError("Applied CURTOR must be finite")
    if curtor == 0.0:
        return np.zeros_like(surfaces), np.zeros_like(surfaces)
    profile = (inp.pcurr_type, inp.ac, inp.ac_aux_s, inp.ac_aux_f)
    edge = float(np.reshape(np.asarray(helpers.current(*profile, 1.0)), ()))
    if not np.isfinite(edge) or abs(edge) <= np.finfo(float).eps * abs(curtor):
        raise ValueError("Applied current profile cannot be normalized by VMEX")
    scale = curtor / edge
    current = scale * np.asarray(helpers.current(*profile, surfaces))
    derivative = scale * np.asarray(helpers.current_derivative(*profile, surfaces))
    return (_vector(current, "Applied current", size=len(surfaces)),
            _vector(derivative, "Applied derivative", size=len(surfaces)))


def _realized_half_mesh(wout: Any, helpers: SimpleNamespace) -> tuple[np.ndarray, Any, Any]:
    """Return half-mesh coordinates, realized enclosed current in amperes, and its half-mesh derivative."""
    ns = int(wout.ns)
    half = np.asarray(helpers.radial_grids(ns).s_half)[1:]
    realized = float(wout.signgs) * 2 * np.pi / MU0 * helpers.jnp.asarray(wout.buco)[1:]
    return half, realized, helpers.dds_half(realized, 1.0 / (ns - 1))


def applied_derivative(inp: Any, wout: Any, s: np.ndarray, helpers: SimpleNamespace) -> np.ndarray:
    """Reuse the prescribed derivative or differentiate realized WOUT current."""
    if int(inp.ncurr) == 1:
        return prescribed_profile(inp, s, helpers)[1]
    half, _, derivative = _realized_half_mesh(wout, helpers)
    return _vector(helpers.interp_half(derivative, s, half), "Applied derivative", size=len(s))


def prescribed_jdotb(inp: Any, wout: Any, surfaces: np.ndarray, helpers: SimpleNamespace, *,
                     geometry: Any) -> np.ndarray:
    """Evaluate force balance from the prescribed profile after its realization check."""
    current, derivative = prescribed_profile(inp, surfaces, helpers)
    dp = _surface_pressure_gradient(wout, surfaces)
    return _vector(_identity_jdotb(_surface_b2(geometry, surfaces), derivative, dp, current, float(wout.phi[-1])),
                   "Prescribed JdotB", size=len(surfaces))


def wout_jdotb(wout: Any, surfaces: np.ndarray, helpers: SimpleNamespace, *, geometry: Any) -> np.ndarray:
    """Evaluate force balance from the realized half-mesh current of an equilibrium without prescribed current."""
    half, realized, derivative = _realized_half_mesh(wout, helpers)
    current = np.asarray(helpers.interp_half(realized, surfaces, half), dtype=float)
    dIds = np.asarray(helpers.interp_half(derivative, surfaces, half), dtype=float)
    dp = _surface_pressure_gradient(wout, surfaces)
    return _vector(_identity_jdotb(_surface_b2(geometry, surfaces), dIds, dp, current, float(wout.phi[-1])),
                   "Realized WOUT JdotB", size=len(surfaces))


def current_threshold(measured_jdotb: ArrayLike, measured_b2: ArrayLike, settings: dict) -> float:
    """Return the current acceptance bound in A/m² from the measured DKX samples.

    Parameters
    ----------
    measured_jdotb, measured_b2 : array-like
        DKX JdotB in A T/m² and B2 in T² on the measured surfaces.
    settings : dict
        Validated absolute and relative convergence tolerances.

    Returns
    -------
    float
        ``abs_tol + rel_tol * max(abs(J_DKX))`` with ``J = JdotB / sqrt(B2)``.
    """
    measured_j = np.asarray(measured_jdotb) / np.sqrt(np.asarray(measured_b2))
    return settings["abs_tol"] + settings["rel_tol"] * float(np.max(np.abs(measured_j)))


def compare_current(measured_jdotb: ArrayLike, vmex_jdotb: ArrayLike, measured_b2: ArrayLike,
                    settings: dict) -> tuple[float, float]:
    """Return the current residual and threshold in A/m² using DKX B2 for both currents.

    Parameters
    ----------
    measured_jdotb, vmex_jdotb : array-like
        JdotB in A T/m² on the same measured surfaces.
    measured_b2 : array-like
        DKX B2 in T² on those surfaces.
    settings : dict
        Validated absolute and relative convergence tolerances.

    Returns
    -------
    tuple of float
        Infinity-norm residual and its allowed bound in A/m².
    """
    root_b2 = np.sqrt(measured_b2)
    measured_j = np.asarray(measured_jdotb) / root_b2
    vmex_j = np.asarray(vmex_jdotb) / root_b2
    if measured_j.shape != vmex_j.shape or not np.all(np.isfinite(vmex_j)):
        raise ValueError("VMEX current must be finite on every measured DKX surface")
    residual = float(np.max(np.abs(measured_j - vmex_j)))
    return residual, current_threshold(measured_jdotb, measured_b2, settings)


def _current_bound(intended: ArrayLike) -> float:
    return EXPORT_ABS_TOL + EXPORT_REL_TOL * float(np.max(np.abs(intended)))


def serialized_current(inp: Any, wout: Any, helpers: SimpleNamespace) -> tuple[np.ndarray, np.ndarray]:
    """Return half-mesh coordinates and enclosed current from VMEX's input evaluator.

    Parameters
    ----------
    inp, wout : VMEX objects
        Parsed input and equilibrium supplying radial resolution and orientation.
    helpers : SimpleNamespace
        Pinned VMEX input-profile evaluators.

    Returns
    -------
    tuple of ndarray
        Half-mesh coordinates without the dummy axis and enclosed current in amperes.
    """
    grids = helpers.radial_grids(int(wout.ns))
    profiles = helpers.flux_profiles(inp, grids, r00=1.0, signgs=int(wout.signgs))
    half = np.asarray(grids.s_half, dtype=np.float64)[1:]
    realized = int(wout.signgs) * 2 * np.pi / MU0 * np.asarray(profiles["icurv"], dtype=np.float64)[1:]
    return half, realized


def validate_export(path: Path, wout: Any, knots: np.ndarray, derivative: np.ndarray,
                    curtor: float, helpers: SimpleNamespace) -> dict:
    """Check serialized knots and VMEX normalization against the supplied spline."""
    inp = helpers.input_type.from_file(path)
    validate_mapping(inp, wout)
    if int(inp.ncurr) != 1 or inp.pcurr_type != "akima_spline_ip":
        raise ValueError("Feedback input must use NCURR=1 and akima_spline_ip")
    grid = np.asarray(inp.ac_aux_s)
    valid = grid >= 0
    if (not np.array_equal(grid[valid], knots)
            or not np.array_equal(np.asarray(inp.ac_aux_f)[valid], derivative) or float(inp.curtor) != curtor):
        raise ValueError("Serialized derivative knots or CURTOR disagree with the candidate")
    edge = float(helpers.current("akima_spline_ip", np.zeros(21), knots, derivative, 1.0))
    if not np.isfinite(edge) or edge != curtor:
        raise ValueError("CURTOR must equal the VMEX spline integral")
    half, realized = serialized_current(inp, wout, helpers)
    intended = np.asarray(helpers.current("akima_spline_ip", np.zeros(21), knots, derivative, half))
    bound = _current_bound(intended)
    error = float(np.max(np.abs(realized - intended)))
    if not np.all(np.isfinite(intended)) or not np.all(np.isfinite(realized)) or not np.isfinite(error) or error > bound:
        raise ValueError(f"Serialized VMEX current normalization failed, error {error:.6g} A exceeds {bound:.6g} A")
    return {"normalization_error_A": error, "normalization_bound_A": bound}


def validate_applied_equilibrium(inp: Any, wout: Any, helpers: SimpleNamespace) -> dict:
    """Check a feedback-generated equilibrium against the applied current, independently of DKX.

    Parameters
    ----------
    inp, wout : VMEX objects
        Applied NCURR=1 input and its solved equilibrium.
    helpers : SimpleNamespace
        Pinned VMEX profile helpers.

    Returns
    -------
    dict
        Current realization error and bound in amperes.
    """
    if int(inp.ncurr) != 1:
        raise ValueError("Applied current realization requires NCURR=1")
    half, intended = serialized_current(inp, wout, helpers)
    realized = enclosed_from_wout(wout, half)
    if np.any(intended != 0.0) and np.dot(realized, intended) < 0.0:
        raise ValueError("Feedback equilibrium has the opposite current sign to its applied input")
    error = float(np.max(np.abs(realized - intended)))
    bound = _current_bound(intended)
    if not np.isfinite(error) or error > bound:
        raise ValueError(
            f"Feedback equilibrium does not realize the applied current, error {error:.6g} A exceeds {bound:.6g} A"
        )
    edge = float(enclosed_from_wout(wout, np.array([1.0]))[0])
    if not np.isfinite(wout.ctor) or abs(float(wout.ctor) - edge) > _current_bound(np.array([edge])):
        raise ValueError("WOUT ctor disagrees with its half-mesh current edge extrapolation")
    return {"equilibrium_error_A": error, "equilibrium_bound_A": bound}


def validate_realized_current_density(inp: Any, wout: Any, measured: tuple, settings: dict,
                                      helpers: SimpleNamespace, *, geometry: Any) -> dict:
    """Bound the current density by which the realized current departs from the applied profile.

    Parameters
    ----------
    inp, wout : VMEX objects
        Applied NCURR=1 input and its solved equilibrium.
    measured : tuple
        Measured surfaces, JdotB in A T/m², and B2 in T².
    settings : dict
        Validated absolute and relative convergence tolerances.
    helpers : SimpleNamespace
        Pinned VMEX profile and current helpers.
    geometry : RedlGeometry
        VMEX geometry at the measured surfaces.

    Returns
    -------
    dict
        Current-density error of the realized current and its bound in A/m².

    Notes
    -----
    The pinned WOUT current lane is linear in ``buco``. Applied to the difference between realized and
    applied enclosed current, it returns the current density that the realization error adds at the
    measured surfaces under VMEX's own estimator.
    """
    surfaces, measured_jdotb, measured_b2 = measured
    half, intended = serialized_current(inp, wout, helpers)
    difference = enclosed_from_wout(wout, half) - intended
    view = SimpleNamespace(ns=int(wout.ns), signgs=wout.signgs, phi=wout.phi, pres=wout.pres,
                           buco=np.r_[0.0, float(wout.signgs) * MU0 / (2.0 * np.pi) * difference])
    jdotb = np.asarray(helpers.jdotb(view, surfaces, geom=geometry), dtype=float)
    error = float(np.max(np.abs(jdotb) / np.sqrt(measured_b2)))
    bound = 0.1 * current_threshold(measured_jdotb, measured_b2, settings)
    if not np.isfinite(error) or error > bound:
        raise ValueError(
            f"Feedback equilibrium current adds {error:.6g} A/m² of current density beyond the applied profile, "
            f"exceeding {bound:.6g} A/m²"
        )
    return {"realized_current_error": error, "realized_current_bound": bound}


def _write_candidate(applied: Path, candidate: Path, equilibrium: Any, measured: tuple,
                     settings: dict, helpers: SimpleNamespace, *, geometry: Any = None) -> dict:
    """Validate a relaxed current input before replacing the candidate output."""
    inp = helpers.input_type.from_file(applied)
    if geometry is None:
        geometry = helpers.geometry(equilibrium, measured[0])
    knots, derivative = solve_spline_derivative(equilibrium, measured, settings, helpers, geometry=geometry)
    alpha = settings["relaxation"]
    if alpha != 1.0:
        derivative = (1 - alpha) * applied_derivative(inp, equilibrium, knots, helpers) + alpha * derivative
        derivative[0] = 0.0
    curtor = float(helpers.current("akima_spline_ip", np.zeros(21), knots, derivative, 1.0))
    candidate.write_text(rewrite_current_profile(applied.read_text(), knots, derivative, curtor))
    evidence = validate_export(candidate, equilibrium, knots, derivative, curtor, helpers)
    return {**evidence, "candidate_kind": "akima", "knots_s": knots.tolist(),
            "knots_dIds_A": derivative.tolist(), "curtor_A": curtor}


def _write_record(path: Path, result: dict) -> None:
    """Publish a complete record with normal umask permissions or the existing file's mode."""
    with atomic_output_path(path) as temporary:
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def _vmex_revision() -> str | None:
    """Read the installed solver revision for the completion record."""
    try:
        provenance = json.loads(importlib.metadata.distribution("vmex").read_text("direct_url.json") or "{}")
    except importlib.metadata.PackageNotFoundError:
        return None
    return provenance.get("vcs_info", {}).get("commit_id")


def run_adapter(*, aggregate: Path, wout: Path, applied_input: Path, candidate: Path,
                record: Path, settings_path: Path, boozer: Path) -> dict:
    """Compare measured current and publish the next input plus convergence evidence.

    Parameters
    ----------
    aggregate, wout, applied_input, boozer : Path
        Accepted Stage 3 samples, matching equilibrium, applied input, and Boozer artifact.
    candidate, record : Path
        Candidate VMEX input and JSON completion destinations.
    settings_path : Path
        JSON containing normalized settings and configuration provenance paths.

    Returns
    -------
    dict
        Completion evidence with current samples, residual, settings, and artifact hashes.
    """
    context = json.loads(settings_path.read_text())
    settings = resolve_settings({"current_density_feedback": context["settings"]})
    if not settings["enabled"]:
        raise ValueError("The current density feedback adapter requires enabled feedback")
    context_inputs = context.get("inputs")
    required = {"common_config", "dkx_config", "effective_config"}
    if not isinstance(context_inputs, dict) or not required <= context_inputs.keys():
        raise ValueError("Current density feedback context lacks common, DKX, or effective configuration provenance")
    paths = dict(context_inputs)
    paths.update(aggregate=aggregate, wout=wout, boozer=boozer, applied_input=applied_input,
                 context=settings_path)
    destinations = {candidate.resolve(), record.resolve()}
    if len(destinations) != 2 or destinations.intersection(Path(path).resolve() for path in paths.values()):
        raise ValueError(
            "Candidate input and completion record must be distinct from each other and every source input"
        )
    for path in paths.values():
        if not Path(path).is_file():
            raise ValueError(f"Current density feedback source file is missing, {path}")
    measured_s, measured_jdotb, measured_b2 = read_current(aggregate, wout)
    helpers = load_vmex_helpers()
    equilibrium = helpers.read_wout(wout)
    inp = helpers.input_type.from_file(applied_input)
    validate_mapping(inp, equilibrium)
    geometry = helpers.geometry(equilibrium, measured_s)
    diagnostics = {}
    if int(inp.ncurr) == 1:
        diagnostics.update(validate_applied_equilibrium(inp, equilibrium, helpers))
        diagnostics.update(validate_realized_current_density(
            inp, equilibrium, (measured_s, measured_jdotb, measured_b2), settings, helpers, geometry=geometry,
        ))
    if int(inp.ncurr) == 1:
        diagnostics["current_evaluation"] = "prescribed_profile"
        vmex_jdotb = prescribed_jdotb(inp, equilibrium, measured_s, helpers, geometry=geometry)
    else:
        diagnostics["current_evaluation"] = "wout_half_mesh"
        vmex_jdotb = wout_jdotb(equilibrium, measured_s, helpers, geometry=geometry)
    residual, threshold = compare_current(measured_jdotb, vmex_jdotb, measured_b2, settings)
    converged = residual <= threshold
    # Stage and validate both files before publishing either. The record is last,
    # so an interrupted publication is rejected on resume by its artifact hashes.
    with atomic_output_path(record) as temporary_record:
        with atomic_output_path(candidate) as temporary:
            if converged:
                temporary.write_bytes(applied_input.read_bytes())
                diagnostics["candidate_kind"] = "copied"
            else:
                diagnostics.update(_write_candidate(
                    applied_input, temporary, equilibrium, (measured_s, measured_jdotb, measured_b2), settings, helpers,
                    geometry=geometry,
                ))
            paths["candidate_input"] = temporary
            result = build_record(
                status="converged" if converged else "continue", residual=residual, threshold=threshold,
                settings=settings, paths=paths, measured_s=measured_s.tolist(),
                j_dkx=(measured_jdotb / np.sqrt(measured_b2)).tolist(),
                j_vmex=(vmex_jdotb / np.sqrt(measured_b2)).tolist(),
                vmex_revision=_vmex_revision(), **diagnostics,
            )
            _write_record(temporary_record, result)
            validate_record(temporary_record, settings=settings)
            result["artifacts"]["candidate_input"]["path"] = str(candidate)
            _write_record(temporary_record, result)
    return result


def main(argv: list[str] | None = None) -> int:
    """Run the adapter CLI and propagate conversion failures.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments, defaulting to the process arguments.

    Returns
    -------
    int
        Zero on success and one on conversion failure.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("aggregate", "wout", "input", "candidate", "record", "settings", "boozer"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = run_adapter(aggregate=args.aggregate, wout=args.wout, applied_input=args.input,
                             candidate=args.candidate, record=args.record, settings_path=args.settings,
                             boozer=args.boozer)
    except Exception:
        logger.exception("Current density feedback failed")
        return 1
    print(f"Current density feedback {result['status']}: residual {result['residual']:.6g}, "
          f"threshold {result['threshold']:.6g} A/m^2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
