"""Minimal GPU-ready, self-consistent electromagnetic 3D3V example."""

import jax
import jax.numpy as jnp

from jaxincell import (
    Simulation3D3V,
    divergence_magnetic_residual_3d,
    elementary_charge,
    gauss_residual_3d,
    mass_electron,
    mass_proton,
)


def main():
    particles_per_species = 2048
    key = jax.random.PRNGKey(1701)
    electron_positions = jax.random.uniform(key, (particles_per_species, 3))
    # Coincident ions make the initial state exactly neutral.  The counter-
    # streaming electrons then create current and electromagnetic structure.
    ion_positions = electron_positions
    positions = jnp.concatenate((electron_positions, ion_positions), axis=0)

    electron_velocity = jnp.zeros((particles_per_species, 3))
    electron_velocity = electron_velocity.at[:, 0].set(
        2.0e6 * (-1.0) ** jnp.arange(particles_per_species)
    )
    velocities = jnp.concatenate(
        (electron_velocity, jnp.zeros_like(electron_velocity)), axis=0
    )
    charges = jnp.concatenate(
        (
            -elementary_charge * jnp.ones(particles_per_species),
            elementary_charge * jnp.ones(particles_per_species),
        )
    )
    masses = jnp.concatenate(
        (
            mass_electron * jnp.ones(particles_per_species),
            mass_proton * jnp.ones(particles_per_species),
        )
    )

    simulation = Simulation3D3V(
        grid_shape=(16, 16, 16),
        box_size=(1.0, 1.0, 1.0),
        cfl=0.25,
    )
    final = simulation.run(
        positions,
        velocities,
        charges,
        masses,
        num_steps=10,
        return_history=False,
    )
    final["electric_field"].block_until_ready()

    gauss = gauss_residual_3d(
        final["electric_field"], final["charge_density"], simulation.box_size
    )
    div_b = divergence_magnetic_residual_3d(
        final["magnetic_field"], simulation.box_size
    )
    print(f"backend: {jax.default_backend()}")
    print(f"max Gauss residual: {jnp.max(jnp.abs(gauss)):.3e}")
    print(f"max div(B): {jnp.max(jnp.abs(div_b)):.3e}")


if __name__ == "__main__":
    main()
