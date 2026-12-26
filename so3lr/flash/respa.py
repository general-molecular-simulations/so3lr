"""Symplectic single-VJP r-RESPA integrators for SO3LR-Flash MD.

Splits fast short-range forces from slow long-range + PME forces (with Ewald
self/background and per-species mean-field terms included in the fast force so
the slow force is smooth).  Each macrostep of ``n_respa`` substeps of size ``dt``
evaluates ``n_respa - 1`` fast force calls (via ``lax.fori_loop``, so XLA traces
the GNN only once) plus one combined force call returning exact physical
``E_total`` and ``F_comb = F_fast + n_respa * F_slow`` in a single GNN backward.

References:
  - r-RESPA: Tuckerman, Berne & Martyna, J. Chem. Phys. 97, 1990 (1992),
    https://doi.org/10.1063/1.463137
  - Constrained MTS Langevin (g-BAOAB): Leimkuhler & Matthews, Proc. R. Soc. A 472, 20160138 (2016),
    https://doi.org/10.1098/rspa.2016.0138
"""
from contextlib import contextmanager

import jax.numpy as jnp
import jax_md
from jax import lax, random


_jaxmd_chain = jax_md.simulate.nose_hoover_chain


def nose_hoover_chain(dt, chain_length, chain_steps, sy_steps, tau):
    """``jax_md.simulate.nose_hoover_chain`` with its half step written out: jax-md's nested scans
    cost a GPU a kernel for every number of every round, more than the forces of a small system.
    The momenta are scaled once, by the product of the rounds' factors. Same results to round-off."""
    fns = _jaxmd_chain(dt, chain_length, chain_steps, sy_steps, tau)
    weights = jnp.asarray(jax_md.simulate.SUZUKI_YOSHIDA_WEIGHTS[sy_steps], jnp.float32)
    steps = jnp.tile(dt / chain_steps * weights, chain_steps).astype(jnp.float32)    # as jax-md's

    def half_step(P, state, kT):
        dof_kT, Q = state.degrees_of_freedom * kT, list(state.mass)

        def one_round(carry, d):
            xi, p, KE, log_scale = carry
            p = list(p)

            def kick(m):
                """A quarter step of link m's force between two eighths of drag by the link above."""
                G = p[m - 1] ** 2 / Q[m - 1] - kT if m else 2 * KE - dof_kT
                s = jnp.exp(-d / 8 * p[m + 1] / Q[m + 1]) if m + 1 < chain_length else 1.0
                p[m] = s * (s * p[m] + d / 4 * G)

            for m in reversed(range(chain_length)):
                kick(m)
            drag = -d / 2 * p[0] / Q[0]
            KE = KE + KE * jnp.expm1(2 * drag)
            xi = [x + d / 2 * pm / q for x, pm, q in zip(xi, p, Q)]
            for m in range(chain_length):
                kick(m)
            return (xi, p, KE, log_scale + drag), None

        # no loop for a usual chain; a long one keeps a loop, or XLA takes minutes to compile it
        carry = list(state.position), list(state.momentum), state.kinetic_energy, jnp.zeros_like(state.kinetic_energy)
        (xi, p, KE, log_scale), _ = lax.scan(one_round, carry, steps,
                                             unroll=min(len(steps), max(1, 30 // chain_length)))
        return (P + P * jnp.expm1(log_scale),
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


def respa_vv(eval_fast, eval_comb, dt, n_respa, R, P, F_comb, mass, box, carry,
             *, cons=None, fail_tolerance=1e-4):
    """One symplectic r-RESPA-n velocity-Verlet macrostep (``n_respa`` substeps of ``dt``),
    with optional SETTLE/RATTLE constraints (``cons`` may be None or have empty ``groups``).

    ``eval_fast(R, carry) -> (F_fast, carry')`` evaluates fast forces (no LR/PME).
    ``eval_comb(R, carry) -> (E_total, F_comb, carry')`` evaluates exact physical ``E_total``
    and the combined force ``F_comb = F_fast + n_respa * F_slow`` in one backward pass.
    On entry, ``F_comb`` is ``F_comb(R)``; on exit, the returned ``F_comb_n`` is
    ``F_comb(R_n)`` ready for the next macrostep.
    Returns ``(R_n, P_n, E_total_n, F_comb_n, carry_n)``.
    """
    has_cons = cons is not None and bool(cons.groups)
    mass = _mass(mass, R)

    def _shake_wrap(R_ref, Ru):
        if not has_cons:
            return _wrap(Ru, box), jnp.zeros_like(Ru)
        G, err = cons.shake(R_ref, Ru, box)
        R1 = _wrap(Ru + G / mass, box)
        R1 = jnp.where(err <= fail_tolerance, R1, jnp.nan)
        return R1, G

    def _proj(R_cur, P_cur):
        return cons.project_momenta(R_cur, P_cur, mass, box) if has_cons else P_cur

    def inner_step(_, loop_st):
        R_c, P_c, F_c, car = loop_st
        P_c = P_c + 0.5 * dt * F_c
        Ru = R_c + dt * P_c / mass
        R1, G = _shake_wrap(R_c, Ru)
        P_c = P_c + G / dt
        F1, car = eval_fast(R1, car)
        P1 = _proj(R1, P_c + 0.5 * dt * F1)
        return R1, P1, F1, car

    if n_respa > 1:
        R, P, F_cur, carry = lax.fori_loop(0, n_respa - 1, inner_step, (R, P, F_comb, carry))
    else:
        F_cur = F_comb
    P = P + 0.5 * dt * F_cur
    Ru = R + dt * P / mass
    R, G = _shake_wrap(R, Ru)
    P = P + G / dt
    E_n, F_comb_n, carry = eval_comb(R, carry)
    P = _proj(R, P + 0.5 * dt * F_comb_n)
    return R, P, E_n, F_comb_n, carry


def respa_nve(eval_fast, eval_comb, dt, n_respa, box, *, cons=None, fail_tolerance=1e-4):
    """One r-RESPA-n NVE macrostep ``(state, carry) -> (state', E_total, carry')`` on
    ``jax_md.simulate.NVEState`` (``state.force`` holds ``F_comb`` while inside the RESPA loop)."""
    def macro_step(state, carry):
        dt_s = jnp.asarray(dt, state.position.dtype)
        R, P, E1, F_comb1, carry = respa_vv(
            eval_fast, eval_comb, dt_s, n_respa,
            state.position, state.momentum, state.force, state.mass, box, carry,
            cons=cons, fail_tolerance=fail_tolerance)
        return state.set(position=R, momentum=P, force=F_comb1), E1, carry
    return macro_step


def respa_nvt_nose_hoover(eval_fast, eval_comb, dt, n_respa, kT, box,
                          chain_length=3, chain_steps=2, sy_steps=3, tau=None,
                          *, cons=None, fail_tolerance=1e-4):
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
            state.position, P, state.force, state.mass, box, carry,
            cons=cons, fail_tolerance=fail_tolerance)
        c = c.set(kinetic_energy=_kinetic(P, state.mass))
        P, c = chain.half_step(P, c, kT)
        return state.set(position=R, momentum=P, force=F_comb1, chain=c), E1, carry
    return macro_step


def respa_nvt_langevin(eval_fast, eval_comb, dt, n_respa, kT, box, gamma, remove_com=True,
                       *, cons=None, fail_tolerance=1e-4):
    """One r-RESPA-n Langevin (MTS-BAOAB / MTS-g-BAOAB) macrostep
    ``(state, carry) -> (state', E_total, carry')`` on ``jax_md.simulate.NVTLangevinState``."""
    has_cons = cons is not None and bool(cons.groups)

    def macro_step(state, carry):
        dt_s = jnp.asarray(dt, state.position.dtype)
        h = 0.5 * dt_s
        mass = _mass(state.mass, state.position)
        c1 = jnp.exp(-gamma * dt_s)
        c2 = jnp.sqrt(kT * (1.0 - c1 ** 2))

        def _proj(R_cur, P_cur):
            return cons.project_momenta(R_cur, P_cur, mass, box) if has_cons else P_cur

        def _drift(R_cur, P_cur):
            Ru = R_cur + h * P_cur / mass
            if not has_cons:
                return _wrap(Ru, box), P_cur
            G, err = cons.shake(R_cur, Ru, box)
            R1 = jnp.where(err <= fail_tolerance, _wrap(Ru + G / mass, box), jnp.nan)
            return R1, cons.project_momenta(R1, P_cur + G / h, mass, box)

        def _half_bao(R_cur, P_cur, F_cur, key):
            P_cur = _proj(R_cur, P_cur + h * F_cur)
            R_cur, P_cur = _drift(R_cur, P_cur)
            key, split = random.split(key)
            P_cur = c1 * P_cur + c2 * jnp.sqrt(mass) * random.normal(split, P_cur.shape, dtype=P_cur.dtype)
            if remove_com:
                P_cur = _no_com(P_cur, mass)
            P_cur = _proj(R_cur, P_cur)
            R_cur, P_cur = _drift(R_cur, P_cur)
            return R_cur, P_cur, key

        def inner_step(_, loop_st):
            R_c, P_c, F_c, key, car = loop_st
            R1, P1, key = _half_bao(R_c, P_c, F_c, key)
            F1, car = eval_fast(R1, car)
            P1 = _proj(R1, P1 + h * F1)
            return R1, P1, F1, key, car

        R, P, F_cur, rng = state.position, state.momentum, state.force, state.rng
        if n_respa > 1:
            R, P, F_cur, rng, carry = lax.fori_loop(
                0, n_respa - 1, inner_step, (R, P, F_cur, rng, carry))
        R, P, rng = _half_bao(R, P, F_cur, rng)
        E1, F_comb1, carry = eval_comb(R, carry)
        P = _proj(R, P + h * F_comb1)
        return state.set(position=R, momentum=P, force=F_comb1, rng=rng), E1, carry
    return macro_step
