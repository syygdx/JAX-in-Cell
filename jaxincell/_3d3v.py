"""GPU-first, self-consistent 3D3V electromagnetic PIC primitives.

The original JAX-in-Cell solver is a 1D grid with three-component particle
velocities (1D3V).  This module deliberately keeps that API intact and adds a
real 3D3V path.  The first implementation targets periodic boxes, which is the
natural setting for a spectral Maxwell solver and the least ambiguous place to
validate the physics.

Numerical choices
-----------------
* Fields live on a collocated periodic grid.  Maxwell curls are evaluated with
  a pseudo-spectral derivative (three FFTs per curl), which is highly efficient
  on GPUs and has no finite-difference anisotropy at resolved wavelengths.
* Particles use cloud-in-cell (CIC) gather/deposit.  Charge and current use the
  same shape function and the current is deposited at the particle midpoint.
* After every Maxwell update, E is projected to Gauss' law and B is projected
  to its solenoidal subspace.  This removes the small continuity error caused
  by the midpoint current approximation and makes the electromagnetic state
  self-consistent at every stored step:
  div(E) = rho_resolved/epsilon_0,  div(B) = 0.
* Particle motion uses the Boris algorithm, with an optional relativistic
  momentum form.  Periodic, reflecting, and absorbing particle boundaries are
  supported; the field solver remains periodic in this initial 3D path.

All arrays use the leading particle axis or the trailing vector axis described
in the function docstrings.  The functions are pure JAX functions and can be
called directly inside ``jax.jit``/``jax.lax.scan``.
"""

from __future__ import annotations

from functools import partial
from typing import Iterable, Mapping, Sequence

import jax
import jax.numpy as jnp
from jax import lax

from ._constants import epsilon_0, mu_0, speed_of_light

__all__ = [
    "cic_deposit_3d",
    "cic_gather_3d",
    "spectral_curl_3d",
    "project_electric_gauss_3d",
    "project_magnetic_divergence_3d",
    "boris_push_3d3v",
    "initialize_3d3v_state",
    "step_3d3v",
    "run_3d3v",
    "gauss_residual_3d",
    "divergence_magnetic_residual_3d",
    "field_energy_3d",
    "Simulation3D3V",
]


def _as_box(box_size: Sequence[float] | jax.Array) -> jax.Array:
    box = jnp.asarray(box_size)
    if box.shape != (3,):
        raise ValueError(f"box_size must have shape (3,), got {box.shape}.")
    return box


def _validate_grid_and_box(grid_shape: Sequence[int], box_size: Sequence[float]):
    if len(grid_shape) != 3 or any(int(n) < 2 for n in grid_shape):
        raise ValueError("grid_shape must contain three integers >= 2.")
    box = _as_box(box_size)
    # Do not convert a value check to Python bool here: this helper is also
    # reached while ``box`` is an XLA tracer inside step_3d3v.
    return tuple(int(n) for n in grid_shape), box


def _cic_geometry(
    positions: jax.Array,
    grid_shape: tuple[int, int, int],
    box_size: jax.Array,
):
    """Return the eight wrapped CIC indices and their weights.

    Positions are interpreted in ``[0, L)``.  ``mod`` makes the operation
    robust to particles that crossed a periodic boundary between pushes.
    The returned index arrays have shape ``(8, N)`` and weights ``(8, N)``.
    """
    scaled = jnp.mod(positions, box_size) / box_size * jnp.asarray(grid_shape)
    lower = jnp.floor(scaled).astype(jnp.int32)
    frac = scaled - lower
    base = tuple(lower[:, axis] % grid_shape[axis] for axis in range(3))
    upper = tuple((lower[:, axis] + 1) % grid_shape[axis] for axis in range(3))

    indices = []
    weights = []
    for bx in (0, 1):
        for by in (0, 1):
            for bz in (0, 1):
                ix = upper[0] if bx else base[0]
                iy = upper[1] if by else base[1]
                iz = upper[2] if bz else base[2]
                wx = frac[:, 0] if bx else 1.0 - frac[:, 0]
                wy = frac[:, 1] if by else 1.0 - frac[:, 1]
                wz = frac[:, 2] if bz else 1.0 - frac[:, 2]
                indices.append((ix, iy, iz))
                weights.append(wx * wy * wz)
    return indices, jnp.stack(weights, axis=0)


def cic_deposit_3d(
    positions: jax.Array,
    values: jax.Array,
    grid_shape: Sequence[int],
    box_size: Sequence[float] | jax.Array,
) -> jax.Array:
    """Deposit scalar or vector particle values with periodic CIC.

    Parameters
    ----------
    positions:
        Particle positions, shape ``(N, 3)``.
    values:
        Scalar values ``(N,)`` or vectors ``(N, C)``.  The result is divided
        by the cell volume, so charges become charge density and ``q*v``
        becomes current density.
    grid_shape, box_size:
        Number of cells and physical lengths in x, y, z.
    """
    shape, box = _validate_grid_and_box(grid_shape, box_size)
    positions = jnp.asarray(positions)
    values = jnp.asarray(values)
    working_dtype = jnp.result_type(positions.dtype, values.dtype)
    positions = positions.astype(working_dtype)
    values = values.astype(working_dtype)
    box = box.astype(working_dtype)
    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError(f"positions must have shape (N, 3), got {positions.shape}.")
    if values.shape[0] != positions.shape[0]:
        raise ValueError("values and positions must have the same particle count.")

    vector_values = values.ndim == 2
    channels = values.shape[1] if vector_values else None
    out_shape = shape + ((channels,) if vector_values else ())
    deposited = jnp.zeros(out_shape, dtype=values.dtype)
    indices, weights = _cic_geometry(positions, shape, box)
    for corner, index in enumerate(indices):
        contribution = values * (weights[corner, :, None] if vector_values else weights[corner])
        deposited = deposited.at[index].add(contribution)
    cell_volume = jnp.prod(box / jnp.asarray(shape))
    return deposited / cell_volume


def cic_gather_3d(
    positions: jax.Array,
    field: jax.Array,
    box_size: Sequence[float] | jax.Array,
) -> jax.Array:
    """Interpolate a grid scalar/vector field to ``(N, 3)`` positions."""
    box = _as_box(box_size)
    if field.ndim not in (3, 4):
        raise ValueError("field must have shape (Nx, Ny, Nz) or (Nx, Ny, Nz, C).")
    shape = tuple(int(n) for n in field.shape[:3])
    indices, weights = _cic_geometry(jnp.asarray(positions), shape, box)
    gathered = jnp.zeros((positions.shape[0],) + field.shape[3:], dtype=field.dtype)
    for corner, index in enumerate(indices):
        gathered = gathered + weights[corner].reshape((-1,) + (1,) * (field.ndim - 3)) * field[index]
    return gathered


def _spectral_wave_numbers(grid_shape: tuple[int, int, int], box_size: jax.Array):
    # fftfreq uses cycles per length; Maxwell's equations require radians.
    axes = []
    for n, length in zip(grid_shape, box_size):
        wave_numbers = (
            2 * jnp.pi * jnp.fft.fftfreq(n, d=length / n)
        ).astype(box_size.dtype)
        if n % 2 == 0:
            # A Nyquist cosine has zero derivative at every real grid point.
            # Setting this entry to zero preserves Hermitian symmetry and keeps
            # spectral derivatives real instead of silently discarding an
            # imaginary Nyquist derivative after the inverse FFT.
            wave_numbers = wave_numbers.at[n // 2].set(0.0)
        axes.append(wave_numbers)
    return jnp.meshgrid(*axes, indexing="ij")


def _spectral_projection_data(field: jax.Array, box_size: jax.Array):
    shape = tuple(int(n) for n in field.shape[:3])
    kx, ky, kz = _spectral_wave_numbers(shape, box_size)
    k2 = kx * kx + ky * ky + kz * kz
    safe_k2 = jnp.where(k2 == 0, 1.0, k2)
    return kx, ky, kz, k2, safe_k2


@partial(jax.jit, inline=True)
def spectral_curl_3d(field: jax.Array, box_size: jax.Array) -> jax.Array:
    """Compute ``curl(field)`` with an exact periodic spectral derivative."""
    kx, ky, kz, _, _ = _spectral_projection_data(field, box_size)
    field_k = jnp.fft.fftn(field, axes=(0, 1, 2))
    curl_k = 1j * jnp.stack(
        (
            ky * field_k[..., 2] - kz * field_k[..., 1],
            kz * field_k[..., 0] - kx * field_k[..., 2],
            kx * field_k[..., 1] - ky * field_k[..., 0],
        ),
        axis=-1,
    )
    return jnp.fft.ifftn(curl_k, axes=(0, 1, 2)).real


@partial(jax.jit, inline=True)
def project_electric_gauss_3d(
    electric_field: jax.Array,
    charge_density: jax.Array,
    box_size: jax.Array,
) -> jax.Array:
    """Project E so its periodic divergence equals resolved ``rho/eps0``.

    A periodic Poisson problem only has a solution for zero-mean charge.  The
    mean charge is therefore treated as the uniform neutralizing background.
    Pure Nyquist modes on even grids are also removed because a real spectral
    first derivative cannot represent them.  Both are standard periodic PIC
    conventions and suppress only modes at or beyond the grid resolution.
    """
    kx, ky, kz, k2, safe_k2 = _spectral_projection_data(electric_field, box_size)
    electric_k = jnp.fft.fftn(electric_field, axes=(0, 1, 2))
    rho_k = jnp.fft.fftn(charge_density, axes=(0, 1, 2))
    rho_k = jnp.where(k2 == 0, 0.0, rho_k) / epsilon_0
    divergence_k = 1j * (
        kx * electric_k[..., 0] + ky * electric_k[..., 1] + kz * electric_k[..., 2]
    )
    error_k = rho_k - divergence_k
    correction = -1j * jnp.stack((kx, ky, kz), axis=-1) * (error_k / safe_k2)[..., None]
    correction = jnp.where((k2 == 0)[..., None], 0.0, correction)
    return jnp.fft.ifftn(electric_k + correction, axes=(0, 1, 2)).real


@partial(jax.jit, inline=True)
def project_magnetic_divergence_3d(
    magnetic_field: jax.Array,
    box_size: jax.Array,
) -> jax.Array:
    """Remove the longitudinal Fourier component of B (enforce div(B)=0)."""
    kx, ky, kz, k2, safe_k2 = _spectral_projection_data(magnetic_field, box_size)
    magnetic_k = jnp.fft.fftn(magnetic_field, axes=(0, 1, 2))
    kdot_b = kx * magnetic_k[..., 0] + ky * magnetic_k[..., 1] + kz * magnetic_k[..., 2]
    transverse = magnetic_k - jnp.stack((kx, ky, kz), axis=-1) * (kdot_b / safe_k2)[..., None]
    transverse = jnp.where((k2 == 0)[..., None], magnetic_k, transverse)
    return jnp.fft.ifftn(transverse, axes=(0, 1, 2)).real


@partial(jax.jit, inline=True)
def boris_push_3d3v(
    positions: jax.Array,
    velocities: jax.Array,
    charges: jax.Array,
    masses: jax.Array,
    electric_at_particles: jax.Array,
    magnetic_at_particles: jax.Array,
    dt: float,
    relativistic: bool = False,
):
    """Vectorized non-relativistic or relativistic Boris particle push."""
    q = charges.reshape((-1, 1))
    m = masses.reshape((-1, 1))
    qm = q / m
    half_e = 0.5 * dt * qm * electric_at_particles

    def nonrelativistic(_):
        v_minus = velocities + half_e
        t = 0.5 * dt * qm * magnetic_at_particles
        s = 2.0 * t / (1.0 + jnp.sum(t * t, axis=-1, keepdims=True))
        v_prime = v_minus + jnp.cross(v_minus, t)
        v_plus = v_minus + jnp.cross(v_prime, s)
        v_new = v_plus + half_e
        return positions + dt * v_new, v_new

    def relativistic_push(_):
        speed2 = jnp.sum(velocities * velocities, axis=-1, keepdims=True)
        gamma = 1.0 / jnp.sqrt(jnp.maximum(1.0 - speed2 / speed_of_light**2, 1e-12))
        momentum = gamma * m * velocities
        p_minus = momentum + q * electric_at_particles * (0.5 * dt)
        gamma_minus = jnp.sqrt(1.0 + jnp.sum(p_minus * p_minus, axis=-1, keepdims=True) / (m * m * speed_of_light**2))
        t = (q * dt / (2.0 * m * gamma_minus)) * magnetic_at_particles
        s = 2.0 * t / (1.0 + jnp.sum(t * t, axis=-1, keepdims=True))
        p_prime = p_minus + jnp.cross(p_minus, t)
        p_plus = p_minus + jnp.cross(p_prime, s)
        p_new = p_plus + q * electric_at_particles * (0.5 * dt)
        gamma_new = jnp.sqrt(1.0 + jnp.sum(p_new * p_new, axis=-1, keepdims=True) / (m * m * speed_of_light**2))
        v_new = p_new / (gamma_new * m)
        return positions + dt * v_new, v_new

    # ``relativistic`` is static when this function is called from step_3d3v.
    return lax.cond(relativistic, relativistic_push, nonrelativistic, operand=None)


def _apply_particle_boundaries(
    positions: jax.Array,
    velocities: jax.Array,
    active: jax.Array,
    box_size: jax.Array,
    particle_boundary: tuple[str, str, str],
):
    """Apply per-axis periodic, reflecting, or absorbing particle boundaries."""
    new_positions = positions
    new_velocities = velocities
    new_active = active
    for axis, boundary in enumerate(particle_boundary):
        coordinate = new_positions[:, axis]
        velocity = new_velocities[:, axis]
        length = box_size[axis]
        if boundary == "periodic":
            coordinate = jnp.mod(coordinate, length)
        elif boundary == "reflecting":
            folded = jnp.mod(coordinate, 2.0 * length)
            inside = folded <= length
            coordinate = jnp.where(inside, folded, 2.0 * length - folded)
            new_velocities = new_velocities.at[:, axis].set(jnp.where(inside, velocity, -velocity))
        elif boundary == "absorbing":
            escaped = (coordinate < 0.0) | (coordinate >= length)
            new_active = new_active & ~escaped
            coordinate = jnp.clip(coordinate, 0.0, jnp.nextafter(length, 0.0))
            new_velocities = new_velocities.at[:, axis].set(jnp.where(escaped, 0.0, velocity))
        else:
            raise ValueError(f"Unknown particle boundary {boundary!r}.")
        new_positions = new_positions.at[:, axis].set(coordinate)
    return new_positions, new_velocities, new_active


def _validate_particle_boundary(boundary: Iterable[str]) -> tuple[str, str, str]:
    result = tuple(boundary)
    if len(result) != 3 or any(value not in {"periodic", "reflecting", "absorbing"} for value in result):
        raise ValueError("particle_boundary must contain three values: periodic, reflecting, or absorbing.")
    return result  # type: ignore[return-value]


def _initial_field(
    positions: jax.Array,
    charges: jax.Array,
    grid_shape: tuple[int, int, int],
    box_size: jax.Array,
    electric_field: jax.Array | None,
    magnetic_field: jax.Array | None,
):
    rho = cic_deposit_3d(positions, charges, grid_shape, box_size)
    shape = grid_shape + (3,)
    E = jnp.zeros(shape, dtype=positions.dtype) if electric_field is None else jnp.asarray(electric_field)
    B = jnp.zeros(shape, dtype=positions.dtype) if magnetic_field is None else jnp.asarray(magnetic_field)
    E = project_electric_gauss_3d(E, rho, box_size)
    B = project_magnetic_divergence_3d(B, box_size)
    return rho, E, B


def initialize_3d3v_state(
    positions: jax.Array,
    velocities: jax.Array,
    charges: jax.Array,
    masses: jax.Array,
    grid_shape: Sequence[int],
    box_size: Sequence[float] | jax.Array,
    electric_field: jax.Array | None = None,
    magnetic_field: jax.Array | None = None,
    active: jax.Array | None = None,
) -> dict[str, jax.Array]:
    """Create a validated 3D3V state and initialize fields self-consistently."""
    shape, box = _validate_grid_and_box(grid_shape, box_size)
    positions = jnp.asarray(positions)
    velocities = jnp.asarray(velocities)
    box = box.astype(positions.dtype)
    charges = jnp.asarray(charges)
    masses = jnp.asarray(masses)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3).")
    if velocities.shape != positions.shape:
        raise ValueError("velocities must have the same shape as positions.")
    if charges.shape not in ((positions.shape[0],), (positions.shape[0], 1)):
        raise ValueError("charges must have shape (N,) or (N, 1).")
    if masses.shape not in ((positions.shape[0],), (positions.shape[0], 1)):
        raise ValueError("masses must have shape (N,) or (N, 1).")
    charges = charges.reshape((-1,))
    masses = masses.reshape((-1,))
    if bool(jnp.any(masses <= 0)):
        raise ValueError("All particle masses must be positive.")
    active = jnp.ones((positions.shape[0],), dtype=bool) if active is None else jnp.asarray(active, dtype=bool)
    rho, E, B = _initial_field(positions, charges * active, shape, box, electric_field, magnetic_field)
    J = jnp.zeros(shape + (3,), dtype=positions.dtype)
    return {
        "positions": jnp.mod(positions, box),
        "velocities": velocities,
        "charges": charges,
        "masses": masses,
        "active": active,
        "electric_field": E,
        "magnetic_field": B,
        "charge_density": rho,
        "current_density": J,
    }


@partial(jax.jit, static_argnames=("relativistic", "particle_boundary"))
def step_3d3v(
    state: Mapping[str, jax.Array],
    dt: float,
    box_size: jax.Array,
    relativistic: bool = False,
    particle_boundary: tuple[str, str, str] = ("periodic", "periodic", "periodic"),
):
    """Advance one self-consistent electromagnetic 3D3V PIC step.

    The field update is a centered leapfrog split (half Faraday, full Ampere,
    half Faraday).  Current is deposited at the particle midpoint and E is
    Gauss-projected after the update, so the returned fields and sources obey
    the Maxwell constraints rather than merely drifting toward them.
    """
    positions = state["positions"]
    velocities = state["velocities"]
    charges = state["charges"] * state["active"]
    masses = state["masses"]
    E = state["electric_field"]
    B = state["magnetic_field"]
    grid_shape = tuple(int(n) for n in E.shape[:3])

    E_at_particles = cic_gather_3d(positions, E, box_size)
    B_at_particles = cic_gather_3d(positions, B, box_size)
    pushed_positions, new_velocities = boris_push_3d3v(
        positions,
        velocities,
        charges,
        masses,
        E_at_particles,
        B_at_particles,
        dt,
        relativistic,
    )
    new_positions, new_velocities, new_active = _apply_particle_boundaries(
        pushed_positions,
        new_velocities,
        state["active"],
        box_size,
        particle_boundary,
    )

    # Use the unwrapped pushed position.  Averaging wrapped endpoints would put
    # a particle crossing x=L near the middle of the box and create a spurious
    # long current path.
    midpoint = 0.5 * (positions + pushed_positions)
    midpoint = jnp.mod(midpoint, box_size)
    midpoint_velocity = 0.5 * (velocities + new_velocities)
    current = cic_deposit_3d(midpoint, midpoint_velocity * charges[:, None], grid_shape, box_size)
    rho = cic_deposit_3d(new_positions, charges * new_active, grid_shape, box_size)

    # Symmetric Maxwell update.  The projection steps are not optional
    # diagnostics: they are part of the evolution and enforce the constraints.
    B_half = B - 0.5 * dt * spectral_curl_3d(E, box_size)
    E_new = E + dt * (speed_of_light**2 * spectral_curl_3d(B_half, box_size) - current / epsilon_0)
    E_new = project_electric_gauss_3d(E_new, rho, box_size)
    B_new = B_half - 0.5 * dt * spectral_curl_3d(E_new, box_size)
    B_new = project_magnetic_divergence_3d(B_new, box_size)

    return {
        "positions": new_positions,
        "velocities": new_velocities,
        "charges": state["charges"],
        "masses": masses,
        "active": new_active,
        "electric_field": E_new,
        "magnetic_field": B_new,
        "charge_density": rho,
        "current_density": current,
    }


def run_3d3v(
    state: Mapping[str, jax.Array],
    num_steps: int,
    dt: float,
    box_size: Sequence[float] | jax.Array,
    relativistic: bool = False,
    particle_boundary: Iterable[str] = ("periodic", "periodic", "periodic"),
    return_history: bool = True,
):
    """Run a 3D3V state with a JIT-compiled ``lax.scan`` loop.

    ``num_steps`` is a Python integer so XLA can allocate fixed-size history
    arrays.  Set ``return_history=False`` for long runs where only the final
    state is needed.
    """
    if not isinstance(num_steps, int) or num_steps < 0:
        raise ValueError("num_steps must be a non-negative integer.")
    boundary = _validate_particle_boundary(particle_boundary)
    state_dtype = state["electric_field"].dtype
    box = jnp.asarray(_as_box(box_size), dtype=state_dtype)
    dt = jnp.asarray(dt, dtype=state_dtype)

    def body_with_history(carry, _):
        next_state = step_3d3v(carry, dt, box, relativistic, boundary)
        snapshot = {
            key: next_state[key]
            for key in (
                "positions",
                "velocities",
                "active",
                "electric_field",
                "magnetic_field",
                "charge_density",
                "current_density",
            )
        }
        return next_state, snapshot

    if return_history:
        return lax.scan(body_with_history, dict(state), None, length=num_steps)

    def body_final_only(carry, _):
        return step_3d3v(carry, dt, box, relativistic, boundary), None

    final_state, _ = lax.scan(body_final_only, dict(state), None, length=num_steps)
    return final_state


@partial(jax.jit, inline=True)
def gauss_residual_3d(electric_field: jax.Array, charge_density: jax.Array, box_size: jax.Array):
    """Return the resolved spectral Gauss-law residual array."""
    kx, ky, kz, k2, _ = _spectral_projection_data(electric_field, box_size)
    E_k = jnp.fft.fftn(electric_field, axes=(0, 1, 2))
    divergence = jnp.fft.ifftn(
        1j * (kx * E_k[..., 0] + ky * E_k[..., 1] + kz * E_k[..., 2]),
        axes=(0, 1, 2),
    ).real
    rho_k = jnp.where(
        k2 == 0,
        0.0,
        jnp.fft.fftn(charge_density, axes=(0, 1, 2)),
    )
    resolved_rho = jnp.fft.ifftn(rho_k, axes=(0, 1, 2)).real
    return divergence - resolved_rho / epsilon_0


@partial(jax.jit, inline=True)
def divergence_magnetic_residual_3d(magnetic_field: jax.Array, box_size: jax.Array):
    """Return the spectral div(B) residual array."""
    kx, ky, kz, _, _ = _spectral_projection_data(magnetic_field, box_size)
    B_k = jnp.fft.fftn(magnetic_field, axes=(0, 1, 2))
    return jnp.fft.ifftn(
        1j * (kx * B_k[..., 0] + ky * B_k[..., 1] + kz * B_k[..., 2]),
        axes=(0, 1, 2),
    ).real


@partial(jax.jit, static_argnames=("relativistic",))
def field_energy_3d(
    electric_field: jax.Array,
    magnetic_field: jax.Array,
    positions: jax.Array,
    velocities: jax.Array,
    masses: jax.Array,
    box_size: jax.Array,
    relativistic: bool = False,
):
    """Return field plus particle kinetic energy for diagnostics."""
    volume = jnp.prod(box_size)
    cell_volume = volume / jnp.prod(jnp.asarray(electric_field.shape[:3]))
    electric_energy = 0.5 * epsilon_0 * jnp.sum(electric_field**2) * cell_volume
    magnetic_energy = 0.5 / mu_0 * jnp.sum(magnetic_field**2) * cell_volume
    speed2 = jnp.sum(velocities**2, axis=-1)
    if relativistic:
        gamma = 1.0 / jnp.sqrt(jnp.maximum(1.0 - speed2 / speed_of_light**2, 1e-12))
        particle_energy = jnp.sum((gamma - 1.0) * masses * speed_of_light**2)
    else:
        particle_energy = 0.5 * jnp.sum(masses * speed2)
    return electric_energy + magnetic_energy + particle_energy


class Simulation3D3V:
    """Small stateful wrapper mirroring the existing ``Simulation`` style.

    Parameters are intentionally explicit for now.  This makes the new solver
    easy to benchmark and avoids silently interpreting 1D TOML parameters as a
    3D mesh.  A later compatibility layer can map the existing parameter
    sections onto this class once boundary conventions are finalized.
    """

    def __init__(
        self,
        grid_shape: Sequence[int] = (16, 16, 16),
        box_size: Sequence[float] = (1.0, 1.0, 1.0),
        dt: float | None = None,
        cfl: float = 0.25,
        relativistic: bool = False,
        particle_boundary: Iterable[str] = ("periodic", "periodic", "periodic"),
        dtype=jnp.float32,
    ):
        self.grid_shape, box = _validate_grid_and_box(grid_shape, box_size)
        self.dtype = jnp.dtype(dtype)
        if self.dtype not in (jnp.dtype(jnp.float32), jnp.dtype(jnp.float64)):
            raise ValueError("dtype must be jax.numpy.float32 or jax.numpy.float64.")
        # The legacy 1D solver globally enables x64.  Cast explicitly here so
        # the 3D GPU path does not accidentally run in slow double precision.
        self.box_size = jnp.asarray(box, dtype=self.dtype)
        if any(float(length) <= 0.0 for length in self.box_size):
            raise ValueError("All box lengths must be positive.")
        self.particle_boundary = _validate_particle_boundary(particle_boundary)
        if not 0.0 < cfl <= 1.0:
            raise ValueError("cfl must be in (0, 1].")
        inverse_spacing_squared = sum(
            (n / float(length)) ** 2
            for length, n in zip(self.box_size, self.grid_shape)
        )
        # Leapfrog Maxwell is stable for dt*c*|k|max <= 2.  The largest
        # representable 3D spectral wave number is bounded by
        # pi*sqrt(dx^-2 + dy^-2 + dz^-2).
        spectral_dt_limit = 2.0 / (
            jnp.pi * speed_of_light * inverse_spacing_squared**0.5
        )
        timestep = float(dt) if dt is not None else cfl * float(spectral_dt_limit)
        if timestep <= 0:
            raise ValueError("dt must be positive.")
        self.dt = jnp.asarray(timestep, dtype=self.dtype)
        self.relativistic = bool(relativistic)

    def initialize(self, positions, velocities, charges, masses, electric_field=None, magnetic_field=None):
        return initialize_3d3v_state(
            jnp.asarray(positions, dtype=self.dtype),
            jnp.asarray(velocities, dtype=self.dtype),
            jnp.asarray(charges, dtype=self.dtype),
            jnp.asarray(masses, dtype=self.dtype),
            self.grid_shape,
            self.box_size,
            None if electric_field is None else jnp.asarray(electric_field, dtype=self.dtype),
            None if magnetic_field is None else jnp.asarray(magnetic_field, dtype=self.dtype),
        )

    def run(self, positions, velocities, charges, masses, num_steps, electric_field=None, magnetic_field=None, return_history=True):
        state = self.initialize(positions, velocities, charges, masses, electric_field, magnetic_field)
        return run_3d3v(
            state,
            num_steps,
            self.dt,
            self.box_size,
            self.relativistic,
            self.particle_boundary,
            return_history,
        )
