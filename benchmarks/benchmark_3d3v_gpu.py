"""Measure cached 3D3V GPU execution separately from XLA compilation."""

import argparse
import os
import time

# JAX otherwise reserves about 75% of the GPU at process startup.  Disabling
# that behavior makes reported memory track the benchmark's real requirement.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp

from jaxincell import (
    Simulation3D3V,
    divergence_magnetic_residual_3d,
    elementary_charge,
    gauss_residual_3d,
    mass_electron,
    mass_proton,
    run_3d3v,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=int, default=64)
    parser.add_argument("--particles", type=int, default=131072)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    return parser.parse_args()


def make_state(simulation, particle_count):
    if particle_count % 2:
        raise ValueError("--particles must be even for a neutral electron/ion pair.")
    species_count = particle_count // 2
    position_key, velocity_key = jax.random.split(jax.random.PRNGKey(1701))
    base_positions = jax.random.uniform(
        position_key, (species_count, 3), dtype=jnp.float32
    )
    positions = jnp.concatenate((base_positions, base_positions), axis=0)
    electron_velocities = 5.0e5 * jax.random.normal(
        velocity_key, (species_count, 3), dtype=jnp.float32
    )
    velocities = jnp.concatenate(
        (electron_velocities, jnp.zeros_like(electron_velocities)), axis=0
    )
    charges = jnp.concatenate(
        (
            -jnp.float32(elementary_charge) * jnp.ones(species_count, jnp.float32),
            jnp.float32(elementary_charge) * jnp.ones(species_count, jnp.float32),
        )
    )
    masses = jnp.concatenate(
        (
            jnp.float32(mass_electron) * jnp.ones(species_count, jnp.float32),
            jnp.float32(mass_proton) * jnp.ones(species_count, jnp.float32),
        )
    )
    return simulation.initialize(positions, velocities, charges, masses)


def main():
    args = parse_args()
    if args.grid < 2 or args.particles < 2 or args.steps < 1 or args.repeats < 1:
        raise ValueError("grid/particles must be >= 2 and steps/repeats must be >= 1.")
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"GPU backend required, got {jax.default_backend()!r}.")

    simulation = Simulation3D3V(
        grid_shape=(args.grid,) * 3,
        box_size=(1.0, 1.0, 1.0),
        cfl=0.25,
        dtype=jnp.float32,
    )
    state = make_state(simulation, args.particles)

    # Closing over static run parameters lets XLA compile one fused scan.  The
    # second invocation reuses that executable and is the actual GPU timing.
    advance = jax.jit(
        lambda initial: run_3d3v(
            initial,
            args.steps,
            simulation.dt,
            simulation.box_size,
            return_history=False,
        )
    )

    start = time.perf_counter()
    compiled_result = advance(state)
    jax.block_until_ready(compiled_result)
    compile_and_run_seconds = time.perf_counter() - start

    start = time.perf_counter()
    result = state
    for _ in range(args.repeats):
        # Feed each result into the next run.  This measures real sustained
        # evolution and keeps the GPU active long enough for coarse monitors.
        result = advance(result)
        jax.block_until_ready(result)
    execution_seconds = time.perf_counter() - start

    gauss = gauss_residual_3d(
        result["electric_field"], result["charge_density"], simulation.box_size
    )
    div_b = divergence_magnetic_residual_3d(
        result["magnetic_field"], simulation.box_size
    )
    gauss.block_until_ready()
    device = next(iter(result["electric_field"].devices()))
    particle_steps = args.particles * args.steps * args.repeats
    gauss_scale = jnp.max(jnp.abs(result["charge_density"] / 8.85418782e-12))
    spacing = 1.0 / args.grid
    div_b_scale = jnp.max(jnp.abs(result["magnetic_field"])) / spacing

    print(f"device: {device}")
    print(f"dtype: {result['electric_field'].dtype}")
    print(f"grid: {args.grid}^3, particles: {args.particles}, steps: {args.steps}")
    print(f"compile + first run: {compile_and_run_seconds:.3f} s")
    print(f"cached GPU runs: {args.repeats} in {execution_seconds:.3f} s")
    print(f"cached time/run: {execution_seconds / args.repeats:.3f} s")
    print(f"particle-steps/s: {particle_steps / execution_seconds:.3e}")
    print(f"max Gauss residual: {jnp.max(jnp.abs(gauss)):.3e}")
    print(f"relative Gauss residual: {jnp.max(jnp.abs(gauss)) / gauss_scale:.3e}")
    print(f"max div(B): {jnp.max(jnp.abs(div_b)):.3e}")
    print(f"relative div(B): {jnp.max(jnp.abs(div_b)) / div_b_scale:.3e}")


if __name__ == "__main__":
    main()
