import numpy as np, jax, jax.numpy as jnp
from penux_ode import models as M


def test_mech_rhs_shape_and_rest_state():
    z = jnp.zeros((3, 4)); th = jnp.tile(jnp.asarray(M.MECH_DEFAULT), (3, 1))
    d = M.mech_rhs(z, th)
    assert d.shape == (3, 4)
    assert np.allclose(np.asarray(d), 0.0)  # no insult, no inflammation: rest state is an equilibrium


def test_forward_shapes_all_models():
    inp = jnp.zeros((5, 24, 33)); last = jnp.zeros((5, M.NT))
    for kind in ["gru", "node", "mech", "hybrid"]:
        p = M.init_params(jax.random.PRNGKey(0), kind, 33)
        fc, lg, _ = M.forward(p, kind, inp, last)
        assert fc.shape == (5, M.HOR, M.NT) and lg.shape == (5,)
        assert np.isfinite(np.asarray(fc)).all()


def test_forecast_anchored_at_last_value():
    inp = jnp.zeros((2, 24, 33)); last = jnp.ones((2, M.NT)) * 3.0
    p = M.init_params(jax.random.PRNGKey(1), "mech", 33)
    p["W"] = jnp.zeros_like(p["W"])
    fc, _, _ = M.forward(p, "mech", inp, last)
    assert np.allclose(np.asarray(fc), 3.0)


def test_alert_engine_scores_and_explains():
    import pandas as pd
    from penux_ode.alert import AlertEngine
    eng = AlertEngine(mean=[85, 80, 120, 18, 97, 37], std=[15, 12, 20, 5, 2, 0.7],
                      k=[0.2, 0.4, 0.3, 0.4, 0.4, 0.2], coef=[-1.5, -0.5, 0.0, 0.0], intercept=-1.0, threshold=0.3)
    falling = pd.DataFrame({"HR": 90, "SBP": 110, "RR": 18, "SpO2": 97, "TempC": np.nan,
                            "MAP": np.linspace(85, 67, 12)})
    r = eng.score(falling)
    assert 0 <= r["risk"] <= 1 and len(r["forecast_map_1_6h"]) == 6 and "MAP" in r["reason"]
    low = falling.assign(MAP=60.0)
    assert eng.score(low)["alert"] is False  # already hypotensive: no early warning


def test_pde_model_shapes_and_stability():
    p = M.init_params(jax.random.PRNGKey(0), "pde", 33)
    fc, lg, _ = M.forward(p, "pde", jnp.zeros((3, 24, 33)), jnp.zeros((3, M.NT)))
    assert fc.shape == (3, M.HOR, M.NT) and np.isfinite(np.asarray(fc)).all()
    prm = dict(p["pde"]); prm.update(c=jnp.full(M.PDE_C, 50.), D=jnp.full(M.PDE_C, 50.), lam=jnp.full(M.PDE_C, 50.))
    u0 = jnp.ones((1, M.PDE_C * M.PDE_N))
    z = M.rk4_path(lambda z, a: M.pde_rhs(z.reshape(1, M.PDE_C, M.PDE_N), a).reshape(1, -1), u0, prm, n_steps=400, save_every=400)
    assert np.isfinite(np.asarray(z)).all() and float(jnp.abs(z).max()) < 10  # bounded coefficients keep RK4 stable


def test_fractional_solvers_match_known_solutions():
    import math
    from penux_ode.fde import abm_linear
    k, t = 0.5, np.arange(1, 7)
    assert np.abs(abm_linear(1.0, k, [1, 0, 0]) - np.exp(-k * t)).max() < 0.01           # alpha = 1: exponential
    assert np.abs(abm_linear(2.0, k, [1, 0, 0]) - np.cos(np.sqrt(k) * t)).max() < 0.01    # alpha = 2: cosine
    ml = lambda z: sum(z ** n / math.gamma(0.5 * n + 1) for n in range(200))           # Mittag-Leffler E_0.5
    assert max(abs(abm_linear(0.5, k, [1, 0, 0])[i] - ml(-k * t[i] ** 0.5)) for i in range(6)) < 0.01
    z = M.frac_abm_path(lambda z, a: -k * z, jnp.ones((1, 1)), jnp.zeros((1, 1)), jnp.zeros((1, 1)), None, jnp.asarray(1.0))
    assert np.abs(np.asarray(z)[0, :, 0] - np.exp(-k * t)).max() < 0.02                 # JAX solver, step 0.5 h


def test_fractional_latent_models_run():
    for kind in ("fnode", "fmech", "fpde"):
        p = M.init_params(jax.random.PRNGKey(0), kind, 33)
        fc, lg, aux = M.forward(p, kind, jnp.zeros((2, 24, 33)), jnp.zeros((2, M.NT)))
        assert fc.shape == (2, M.HOR, M.NT) and 0.5 < float(aux["alpha"]) < 2.5
