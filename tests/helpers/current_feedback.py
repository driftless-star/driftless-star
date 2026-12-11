"""Current candidate evidence for orchestration and record tests."""


def spline_evidence(surfaces=(.25, 1.)):
    knots = [0.] + [float(s) for s in surfaces if s > 0.]
    knots[-1] = 1.
    return dict(candidate_kind="akima", knots_s=knots, knots_dIds_A=[20*s for s in knots],
                curtor_A=10., normalization_error_A=0., normalization_bound_A=1e-5)
