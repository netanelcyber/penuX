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
