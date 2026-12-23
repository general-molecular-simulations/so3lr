"""Symplectic single-VJP r-RESPA integrators for SO3LR-Flash MD.

Splits fast short-range forces from slow long-range + PME forces (with Ewald
self/background and per-species mean-field terms included in the fast force so
the slow force is smooth).  Each macrostep of ``n_respa`` substeps of size ``dt``
evaluates ``n_respa - 1`` fast force calls (via ``lax.fori_loop``, so XLA traces
the GNN only once) plus one combined force call returning exact physical
``E_total`` and ``F_comb = F_fast + n_respa * F_slow`` in a single GNN backward.
"""
from contextlib import contextmanager

import jax
import jax.numpy as jnp
import jax_md
from jax import lax, random


_jaxmd_chain = jax_md.simulate.nose_hoover_chain


def nose_hoover_chain(dt, chain_length, chain_steps, sy_steps, tau):
    """``jax_md.simulate.nose_hoover_chain`` with its half step written out instead of scanned.

    jax-md scans the chain_steps x sy_steps rounds, each with two scans of its own over the chain
    and a pass over the momenta. On a GPU every one of these numbers is a kernel of its own (about
    ten a round, and a host read per loop), which costs a small system more than its forces. Here
    the rounds are plain expressions XLA fuses into a few kernels, and the momenta are scaled once,
    by the product of the rounds' factors. Same state, same rounding of the step fractions
    (float32, as jax-md's): results agree to round-off."""
    fns = _jaxmd_chain(dt, chain_length, chain_steps, sy_steps, tau)
    top = chain_length - 1
    if chain_steps == 1 and sy_steps == 1:
        steps = [dt]
    else:
        weights = jnp.asarray(jax_md.simulate.SUZUKI_YOSHIDA_WEIGHTS[sy_steps], jnp.float32)
        steps = [jnp.float32(dt / chain_steps * w) for w in weights] * chain_steps

    def half_step(P, state, kT):
        KE, Q, dof_kT = state.kinetic_energy, state.mass, state.degrees_of_freedom * kT
        xi, p = list(state.position), list(state.momentum)
        log_scale = 0.0

        def kicked(m, G, d4, d8):
            """p[m] after a quarter kick by G between two eighths of drag by the link above."""
            s = jnp.exp(-d8 * p[m + 1] / Q[m + 1]) if m < top else 1.0
            return s * (s * p[m] + d4 * G)

        for d in steps:
            d2, d4, d8 = d / 2, d / 4, d / 8
            for m in range(top, 0, -1):
                p[m] = kicked(m, p[m - 1] ** 2 / Q[m - 1] - kT, d4, d8)
            p[0] = kicked(0, 2 * KE - dof_kT, d4, d8)
            drag = -d2 * p[0] / Q[0]
            log_scale = log_scale + drag
            grow = jnp.expm1(drag)
            KE = KE + KE * grow * (2 + grow)
            xi = [x + d2 * pm / Q[m] for m, (x, pm) in enumerate(zip(xi, p))]
            G = 2 * KE - dof_kT
            for m in range(top + 1):
                p[m] = kicked(m, G, d4, d8)
                G = p[m] ** 2 / Q[m] - kT
        grow = jnp.expm1(log_scale)
        return (jax.tree.map(lambda x: x + x * grow, P),
                state.set(position=jnp.stack(xi), momentum=jnp.stack(p), kinetic_energy=KE))
    return fns.set(half_step=half_step)


@contextmanager
def unrolled_chains():
    """jax-md's integrators made inside take ``nose_hoover_chain`` above for their thermostat and
    barostat chains (they look theirs up in ``jax_md.simulate`` when made)."""
    jax_md.simulate.nose_hoover_chain = nose_hoover_chain
    try:
        yield
    finally:
        jax_md.simulate.nose_hoover_chain = _jaxmd_chain


def _wrap(R, box):
    return R if box is None else jnp.mod(R, box)


def _mass(mass, R):
    m = jnp.asarray(mass, R.dtype)
    return m.reshape(-1, 1) if m.ndim == 1 else m


def _no_com(P, mass):
    return P - mass * (jnp.sum(P, 0) / jnp.sum(mass * jnp.ones_like(P[:, :1])))


def _kinetic(P, mass):
    return jax_md.quantity.kinetic_energy(momentum=P, mass=mass)


def respa_vv(eval_fast, eval_comb, dt, n_respa, R, P, F_comb, mass, box, carry):
    """One symplectic r-RESPA-n velocity-Verlet macrostep (``n_respa`` substeps of ``dt``).

    ``eval_fast(R, carry) -> (F_fast, carry')`` evaluates fast forces (no LR/PME).
    ``eval_comb(R, carry) -> (E_total, F_comb, carry')`` evaluates exact physical ``E_total``
    and the combined force ``F_comb = F_fast + n_respa * F_slow`` in one backward pass.
    On entry, ``F_comb`` is ``F_comb(R)``; on exit, the returned ``F_comb_n`` is
    ``F_comb(R_n)`` ready for the next macrostep.
    Returns ``(R_n, P_n, E_total_n, F_comb_n, carry_n)``.
    """
    mass = _mass(mass, R)

    def inner_step(_, loop_st):
        R_c, P_c, F_c, car = loop_st
        P_c = P_c + 0.5 * dt * F_c
        R1 = _wrap(R_c + dt * P_c / mass, box)
        F1, car = eval_fast(R1, car)
        return R1, P_c + 0.5 * dt * F1, F1, car

    R, P, F_cur, carry = lax.fori_loop(0, n_respa - 1, inner_step, (R, P, F_comb, carry))
    P = P + 0.5 * dt * F_cur
    R = _wrap(R + dt * P / mass, box)
    E_n, F_comb_n, carry = eval_comb(R, carry)
    P = P + 0.5 * dt * F_comb_n
    return R, P, E_n, F_comb_n, carry


def respa_nve(eval_fast, eval_comb, dt, n_respa, box):
    """One r-RESPA-n NVE macrostep ``(state, carry) -> (state', E_total, carry')`` on
    ``jax_md.simulate.NVEState`` (``state.force`` holds ``F_comb`` while inside the RESPA loop)."""
    def macro_step(state, carry):
        dt_s = jnp.asarray(dt, state.position.dtype)
        R, P, E1, F_comb1, carry = respa_vv(
            eval_fast, eval_comb, dt_s, n_respa,
            state.position, state.momentum, state.force, state.mass, box, carry)
        return state.set(position=R, momentum=P, force=F_comb1), E1, carry
    return macro_step


def respa_nvt_nose_hoover(eval_fast, eval_comb, dt, n_respa, kT, box,
                          chain_length=3, chain_steps=2, sy_steps=3, tau=None):
    """One r-RESPA-n NVT Nose-Hoover macrostep ``(state, carry) -> (state', E_total, carry')``
    on ``jax_md.simulate.NVTNoseHooverState``. The Nose-Hoover chain sits outside the macrostep
    with outer step ``n_respa * dt`` and unchanged physical timescale ``tau``."""
    outer_dt = n_respa * dt
    tau = dt * 100 if tau is None else tau
    chain = nose_hoover_chain(outer_dt, chain_length, chain_steps, sy_steps, tau)

    def macro_step(state, carry):
        dt_s = jnp.asarray(dt, state.position.dtype)
        c = chain.update_mass(state.chain, kT)
        P, c = chain.half_step(state.momentum, c, kT)
        R, P, E1, F_comb1, carry = respa_vv(
            eval_fast, eval_comb, dt_s, n_respa,
            state.position, P, state.force, state.mass, box, carry)
        c = c.set(kinetic_energy=_kinetic(P, state.mass))
        P, c = chain.half_step(P, c, kT)
        return state.set(position=R, momentum=P, force=F_comb1, chain=c), E1, carry
    return macro_step


def respa_nvt_langevin(eval_fast, eval_comb, dt, n_respa, kT, box, gamma, remove_com=True):
    """One r-RESPA-n Langevin (MTS-BAOAB) macrostep
    ``(state, carry) -> (state', E_total, carry')`` on ``jax_md.simulate.NVTLangevinState``."""
    def macro_step(state, carry):
        dt_s = jnp.asarray(dt, state.position.dtype)
        h = 0.5 * dt_s
        mass = _mass(state.mass, state.position)
        c1 = jnp.exp(-gamma * dt_s)
        c2 = jnp.sqrt(kT * (1.0 - c1 ** 2))

        def _half_bao(R_cur, P_cur, F_cur, key):
            P_cur = P_cur + h * F_cur
            R_cur = _wrap(R_cur + h * P_cur / mass, box)
            key, split = random.split(key)
            P_cur = c1 * P_cur + c2 * jnp.sqrt(mass) * random.normal(split, P_cur.shape, dtype=P_cur.dtype)
            if remove_com:
                P_cur = _no_com(P_cur, mass)
            R_cur = _wrap(R_cur + h * P_cur / mass, box)
            return R_cur, P_cur, key

        def inner_step(_, loop_st):
            R_c, P_c, F_c, key, car = loop_st
            R1, P1, key = _half_bao(R_c, P_c, F_c, key)
            F1, car = eval_fast(R1, car)
            return R1, P1 + h * F1, F1, key, car

        R, P, F_cur, rng = state.position, state.momentum, state.force, state.rng
        R, P, F_cur, rng, carry = lax.fori_loop(
            0, n_respa - 1, inner_step, (R, P, F_cur, rng, carry))
        R, P, rng = _half_bao(R, P, F_cur, rng)
        E1, F_comb1, carry = eval_comb(R, carry)
        P = P + h * F_comb1
        return state.set(position=R, momentum=P, force=F_comb1, rng=rng), E1, carry
    return macro_step
