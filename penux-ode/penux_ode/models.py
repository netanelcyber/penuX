"""Differential-equation models for PenuX, written in JAX. Research use only.

Models (all share the same GRU history encoder so that differences come from the dynamics):
  gru      discrete-time baseline: direct multi-horizon head on the encoder state
  node     latent neural ODE (Chen et al. 2018; Rubanova et al. 2019): dz/dt = MLP(z)
  mech     mechanistic latent ODE: 4 compartments (insult P, inflammation N, damage D,
           anti-inflammation C) after the reduced acute-inflammation model of Reynolds et al. (2006),
           with patient-specific rate constants inferred from the history (amortized), linear readout
  hybrid   mech + a small neural correction term + 2 free latent states (grey-box / universal
           differential equation, Rackauckas et al. 2020)
  pde      latent advection-diffusion-reaction PDE over a "time since stimulus" coordinate a in [0, 1]
           (McKendrick-von Foerster transport with diffusion = a distributed, dispersing delay):
             du/dt = -c du/da + D d2u/da2 - lam u + R(u),   u: C channels on an N-point grid in a,
           R a small MLP acting locally in a, no inflow at a=0 during the forecast, no-flux at a=1.
           Solved by the method of lines (upwind advection, central diffusion) and RK4.
  fnode, fmech, fpde   the same latent dynamics with a Caputo time derivative of learned order
           alpha = 0.5 + 2 sigmoid(r) in (0.5, 2.5), solved with the fractional Adams-Bashforth-Moulton
           predictor-corrector (Diethelm, Ford & Freed 2002). The encoder also gives z'(0) and z''(0); they enter
           the Taylor part of the solution through smooth gates sigmoid(20 (alpha - 1)) and
           sigmoid(20 (alpha - 2)), a differentiable relaxation of "use ceil(alpha) initial conditions".
Every forecast is anchored at the last observed value: x(t+h) = x_last + W (z(h) - z(0)).
"""
from __future__ import annotations
import jax, jax.numpy as jnp
import numpy as np

H, HOR, DT = 32, 6, 0.5
NT = 6  # forecast targets
MECH_DEFAULT = np.log(np.array([1.0, 2.0, 1.0, 0.5, 0.5, 1.0, 0.2, 0.5, 0.3]))
NP = len(MECH_DEFAULT)
PDE_C, PDE_N = 4, 8          # channels, grid points in a
PDE_DA = 1.0 / PDE_N


def _dense(key, i, o, scale=1.0):
    return {"W": jax.random.normal(key, (i, o)) * scale / np.sqrt(i), "b": jnp.zeros(o)}


def _apply(p, x):
    return x @ p["W"] + p["b"]


def init_gru(key, i, h):
    k = jax.random.split(key, 2)
    return {"x": _dense(k[0], i, 3 * h), "h": _dense(k[1], h, 3 * h)}


def gru_step(p, h, x):
    gx, gh = _apply(p["x"], x), _apply(p["h"], h)
    hs = h.shape[-1]
    r = jax.nn.sigmoid(gx[..., :hs] + gh[..., :hs]); u = jax.nn.sigmoid(gx[..., hs:2 * hs] + gh[..., hs:2 * hs])
    n = jnp.tanh(gx[..., 2 * hs:] + r * gh[..., 2 * hs:])
    return (1 - u) * n + u * h


def encode(p, inp):
    h0 = jnp.zeros((inp.shape[0], H))
    hT, _ = jax.lax.scan(lambda h, x: (gru_step(p["enc"], h, x), None), h0, jnp.swapaxes(inp, 0, 1))
    return hT


def rk4_path(f, z0, args, n_steps=int(HOR / DT), save_every=int(1 / DT)):
    def step(z, _):
        k1 = f(z, args); k2 = f(z + DT / 2 * k1, args); k3 = f(z + DT / 2 * k2, args); k4 = f(z + DT * k3, args)
        zn = z + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return zn, zn
    _, zs = jax.lax.scan(step, z0, None, length=n_steps)
    return jnp.swapaxes(zs[save_every - 1::save_every], 0, 1)  # (B, HOR, dim)


def _pw(x, a):
    """x**a for x >= 0 with a safe gradient at x = 0."""
    return jnp.where(x > 0, jnp.exp(a * jnp.log(jnp.maximum(x, 1e-12))), 0.0)


def frac_abm_path(f, z0, dz0, ddz0, args, alpha, n_steps=int(HOR / DT), save_every=int(1 / DT), h=DT):
    """Caputo D^alpha z = f(z) on [0, HOR]; returns z at 1..HOR hours, shape (B, HOR, dim)."""
    from jax.scipy.special import gammaln
    g1 = jax.nn.sigmoid(20 * (alpha - 1.0)); g2 = jax.nn.sigmoid(20 * (alpha - 2.0))
    t = h * jnp.arange(n_steps + 1)
    taylor = z0[:, None, :] + g1 * t[None, :, None] * dz0[:, None, :] + g2 * 0.5 * t[None, :, None] ** 2 * ddz0[:, None, :]
    inv_g = jnp.exp(-gammaln(alpha)); c2 = _pw(jnp.asarray(h), alpha) * jnp.exp(-gammaln(alpha + 2))
    ha = _pw(jnp.asarray(h), alpha) / alpha
    fs = [f(z0, args)]; zs = [z0]
    for n in range(n_steps):
        j = jnp.arange(n + 1, dtype=jnp.float32)
        b = ha * (_pw(n + 1 - j, alpha) - _pw(n - j, alpha))
        F = jnp.stack(fs, 1)                                   # (B, n+1, dim)
        zp = taylor[:, n + 1] + inv_g * jnp.einsum("j,bjd->bd", b, F)
        a0 = _pw(jnp.asarray(float(n)), alpha + 1) - (n - alpha) * _pw(jnp.asarray(float(n + 1)), alpha)
        jj = j[1:]
        aj = _pw(n - jj + 2, alpha + 1) + _pw(n - jj, alpha + 1) - 2 * _pw(n - jj + 1, alpha + 1)
        a = jnp.concatenate([a0[None], aj])
        zn = taylor[:, n + 1] + c2 * (f(zp, args) + jnp.einsum("j,bjd->bd", a, F))
        zs.append(zn); fs.append(f(zn, args))
    Z = jnp.stack(zs[1:], 1)
    return Z[:, save_every - 1::save_every]


def mech_rhs(z, theta):
    """Reduced inflammation model. z=(P,N,D,C) >= 0, theta = log rate constants (B, 9)."""
    P, N, D, C = [jax.nn.relu(z[..., i]) for i in range(4)]
    kpg, kpn, knp, knd, mun, kdn, mud, kcn, muc = [jnp.exp(theta[..., i]) for i in range(NP)]
    inh = 1.0 / (1.0 + C ** 2)
    R = inh * (knp * P + knd * D + N)
    fN = inh * N
    dP = kpg * P * (1 - P) - kpn * fN * P
    dN = R / (1 + R) - mun * N
    dD = kdn * fN ** 2 / (0.25 + fN ** 2) - mud * D
    dC = kcn * (N + D) / (1 + N + D) - muc * C
    return jnp.stack([dP, dN, dD, dC], -1)


def pde_rhs(u, prm):
    """u: (B, C, N). Bounded coefficients keep explicit RK4 (step DT) stable."""
    c = 0.15 * jax.nn.sigmoid(prm["c"])[None, :, None]        # advection speed, a-units per hour
    D = 0.005 * jax.nn.sigmoid(prm["D"])[None, :, None]       # diffusion
    lam = 0.25 * jax.nn.sigmoid(prm["lam"])[None, :, None]    # decay
    left = jnp.concatenate([jnp.zeros_like(u[..., :1]), u[..., :-1]], -1)      # inflow 0 at a=0
    right = jnp.concatenate([u[..., 1:], u[..., -1:]], -1)                     # no-flux at a=1
    adv = -c * (u - left) / PDE_DA
    dif = D * (right - 2 * u + left) / PDE_DA ** 2
    loc = jnp.swapaxes(u, 1, 2)                                                # (B, N, C) local reaction
    rea = jnp.swapaxes(_apply(prm["r2"], jnp.tanh(_apply(prm["r1"], loc))), 1, 2)
    return adv + dif - lam * u + rea


def init_params(key, kind, d_in):
    if kind in ("fnode", "fmech", "fpde"):
        p = init_params(key, kind[1:], d_in)
        k2 = jax.random.split(jax.random.fold_in(key, 7), 2)
        L = p["W"].shape[0]
        p["alpha_raw"] = jnp.asarray(np.log(1 / 3.0))            # alpha = 1 at start
        p["dz0"] = _dense(k2[0], H, L, 0.01); p["ddz0"] = _dense(k2[1], H, L, 0.01)
        return p
    ks = jax.random.split(key, 8)
    p = {"enc": init_gru(ks[0], d_in, H)}
    if kind == "gru":
        p["head"] = _dense(ks[1], H, HOR * NT, 0.1); p["cls"] = _dense(ks[2], H, 1, 0.1)
        return p
    if kind == "pde":
        L = PDE_C * PDE_N
        p["z0"] = _dense(ks[1], H, L, 0.1); p["W"] = jax.random.normal(ks[2], (L, NT)) * 0.05
        p["cls"] = _dense(ks[3], H + 2, 1, 0.1)
        p["pde"] = {"c": jnp.zeros(PDE_C), "D": jnp.zeros(PDE_C), "lam": jnp.zeros(PDE_C),
                    "r1": _dense(ks[4], PDE_C, 16), "r2": _dense(ks[5], 16, PDE_C, 0.01)}
        return p
    L = {"node": 8, "mech": 4, "hybrid": 6}[kind]
    p["z0"] = _dense(ks[1], H, L, 0.1)
    p["W"] = jax.random.normal(ks[2], (L, NT)) * 0.1
    p["cls"] = _dense(ks[3], H + 2, 1, 0.1)
    if kind == "node":
        p["f1"] = _dense(ks[4], L, 32); p["f2"] = _dense(ks[5], 32, L, 0.1)
    else:
        p["theta_mu"] = jnp.asarray(MECH_DEFAULT); p["theta"] = _dense(ks[4], H, NP, 0.01)
        p["log_tau"] = jnp.zeros(())
    if kind == "hybrid":
        p["g1"] = _dense(ks[5], L, 16); p["g2"] = _dense(ks[6], 16, L, 0.01)
    return p


def forward(p, kind, inp, last):
    """Returns forecast (B, HOR, NT) in standardized units, hypotension logit (B,), aux dict."""
    h = encode(p, inp)
    if kind == "gru":
        fc = last[:, None, :] + _apply(p["head"], h).reshape(-1, HOR, NT)
        return fc, _apply(p["cls"], h)[:, 0], {}
    z0 = _apply(p["z0"], h)
    aux = {}
    frac = kind in ("fnode", "fmech", "fpde")
    if frac:
        kind = kind[1:]
        alpha = 0.5 + 2.0 * jax.nn.sigmoid(p["alpha_raw"])
        dz0, ddz0 = _apply(p["dz0"], h), _apply(p["ddz0"], h)
        path = lambda f, z, a: frac_abm_path(f, z, dz0, ddz0, a, alpha)
        aux["alpha"] = alpha
    else:
        path = rk4_path
    if kind == "node":
        f = lambda z, a: _apply(p["f2"], jnp.tanh(_apply(p["f1"], z)))
        zs = path(f, z0, None)
    elif kind == "pde":
        B = z0.shape[0]
        f = lambda z, prm: pde_rhs(z.reshape(B, PDE_C, PDE_N), prm).reshape(B, -1)
        zs = path(f, z0, p["pde"])
    else:
        theta = p["theta_mu"] + 2.0 * jnp.tanh(_apply(p["theta"], h))
        tau = jnp.exp(p["log_tau"])
        z0 = z0.at[:, :4].set(jax.nn.softplus(z0[:, :4]))
        if kind == "mech":
            f = lambda z, th: tau * mech_rhs(z, th)
        else:
            def f(z, th):
                m = tau * mech_rhs(z[:, :4], th)
                m = jnp.concatenate([m, -0.1 * z[:, 4:]], -1)
                return m + _apply(p["g2"], jnp.tanh(_apply(p["g1"], z)))
        zs = path(f, z0, theta)
        aux.update({"theta": theta, "z": zs, "z0": z0})
    fc = last[:, None, :] + jnp.einsum("bhl,lt->bht", zs - z0[:, None, :], p["W"])
    feat = jnp.concatenate([h, fc[:, :, 1].min(1, keepdims=True), (zs[:, -1, 2:3] if kind in ("mech", "hybrid") else zs[:, -1, :1])], -1)
    return fc, _apply(p["cls"], feat)[:, 0], aux


def loss_fn(p, kind, batch, lam=1.0, reg=1e-3):
    fc, logit, aux = forward(p, kind, batch["inp"], batch["last"])
    m = jnp.isfinite(batch["fut"])
    se = jnp.where(m, (fc - jnp.nan_to_num(batch["fut"])) ** 2, 0.0)
    mse = se.sum() / jnp.maximum(m.sum(), 1)
    e = batch["elig"]
    bce = -(batch["y"] * jax.nn.log_sigmoid(logit) + (1 - batch["y"]) * jax.nn.log_sigmoid(-logit))
    bce = (bce * e).sum() / jnp.maximum(e.sum(), 1)
    r = 0.0
    if kind == "hybrid":
        r = reg * (jnp.sum(p["g2"]["W"] ** 2) + jnp.sum(p["g1"]["W"] ** 2))
    return mse + lam * bce + r, (mse, bce)
