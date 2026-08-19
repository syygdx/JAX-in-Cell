import jax
import jax.numpy as jnp
import pytest

from jaxincell import (
    Simulation3D3V,
    boris_push_3d3v,
    cic_deposit_3d,
    cic_gather_3d,
    divergence_magnetic_residual_3d,
    gauss_residual_3d,
    project_electric_gauss_3d,
    project_magnetic_divergence_3d,
    spectral_curl_3d,
)


def _gpu_available():
    try:
        return bool(jax.devices("gpu"))
    except RuntimeError:
        return False


def test_cic_deposit_conserves_scalar_and_vector_totals():
    positions = jnp.array(
        [[0.02, 0.41, 0.73], [0.98, 0.06, 0.22], [0.37, 0.51, 0.89]]
    )
    scalar_values = jnp.array([1.5, -0.25, 2.0])
    vector_values = jnp.stack((scalar_values, 2 * scalar_values, -scalar_values), axis=-1)
    shape = (5, 6, 7)
    box = jnp.array([1.0, 2.0, 3.0])
    cell_volume = jnp.prod(box / jnp.asarray(shape))

    scalar_grid = cic_deposit_3d(positions, scalar_values, shape, box)
    vector_grid = cic_deposit_3d(positions, vector_values, shape, box)

    assert jnp.allclose(jnp.sum(scalar_grid) * cell_volume, jnp.sum(scalar_values))
    assert jnp.allclose(
        jnp.sum(vector_grid, axis=(0, 1, 2)) * cell_volume,
        jnp.sum(vector_values, axis=0),
    )


def test_cic_gather_preserves_a_constant_vector_field():
    positions = jnp.array([[0.01, 0.99, 0.5], [0.6, 0.3, 0.2]])
    constant = jnp.array([2.0, -3.0, 0.5])
    field = jnp.broadcast_to(constant, (4, 5, 6, 3))

    gathered = cic_gather_3d(positions, field, jnp.ones(3))

    assert jnp.allclose(gathered, jnp.broadcast_to(constant, (2, 3)))


def test_spectral_curl_matches_resolved_periodic_mode():
    nx, ny, nz = 9, 7, 5
    box = jnp.array([2.0, 3.0, 4.0])
    x = jnp.arange(nx) * box[0] / nx
    wave_number = 4.0 * jnp.pi / box[0]
    field = jnp.zeros((nx, ny, nz, 3))
    field = field.at[..., 1].set(jnp.sin(wave_number * x)[:, None, None])

    curl = spectral_curl_3d(field, box)
    expected_z = wave_number * jnp.cos(wave_number * x)[:, None, None]

    assert jnp.allclose(curl[..., 0], 0.0, atol=1e-11)
    assert jnp.allclose(curl[..., 1], 0.0, atol=1e-11)
    assert jnp.allclose(curl[..., 2], expected_z, rtol=1e-10, atol=1e-10)


def test_field_projections_enforce_both_maxwell_divergence_constraints():
    shape = (5, 6, 7)
    box = jnp.array([1.0, 1.5, 2.0])
    key_e, key_b, key_rho = jax.random.split(jax.random.PRNGKey(7), 3)
    electric = jax.random.normal(key_e, shape + (3,))
    magnetic = jax.random.normal(key_b, shape + (3,))
    charge_density = 1e-12 * jax.random.normal(key_rho, shape)

    electric = project_electric_gauss_3d(electric, charge_density, box)
    magnetic = project_magnetic_divergence_3d(magnetic, box)
    gauss = gauss_residual_3d(electric, charge_density, box)
    div_b = divergence_magnetic_residual_3d(magnetic, box)
    gauss_scale = jnp.max(jnp.abs(charge_density / 8.85418782e-12))

    assert jnp.max(jnp.abs(gauss)) <= 2e-12 * jnp.maximum(gauss_scale, 1.0)
    assert jnp.max(jnp.abs(div_b)) <= 2e-12


def test_boris_magnetic_rotation_preserves_particle_speed():
    positions = jnp.zeros((3, 3))
    velocities = jnp.array([[1.0, 2.0, 0.0], [-2.0, 0.5, 1.0], [0.0, -1.0, 3.0]])
    electric = jnp.zeros_like(velocities)
    magnetic = jnp.broadcast_to(jnp.array([0.0, 0.0, 2.0]), velocities.shape)
    charges = jnp.array([1.0, -1.0, 2.0])
    masses = jnp.array([1.0, 2.0, 4.0])

    _, new_velocities = boris_push_3d3v(
        positions,
        velocities,
        charges,
        masses,
        electric,
        magnetic,
        0.1,
    )

    assert jnp.allclose(
        jnp.sum(new_velocities**2, axis=-1),
        jnp.sum(velocities**2, axis=-1),
        rtol=1e-12,
        atol=1e-12,
    )


def test_self_consistent_3d3v_run_has_expected_shapes_and_constraints():
    positions = jnp.array(
        [[0.15, 0.25, 0.35], [0.65, 0.75, 0.85], [0.35, 0.55, 0.95], [0.85, 0.45, 0.05]]
    )
    velocities = jnp.array(
        [[1e5, 2e4, 0.0], [-1e5, 0.0, 1e4], [0.0, -3e4, 2e4], [0.0, 3e4, -2e4]]
    )
    charges = jnp.array([-1.6e-19, 1.6e-19, -1.6e-19, 1.6e-19])
    masses = jnp.array([9.1e-31, 1.67e-27, 9.1e-31, 1.67e-27])
    simulation = Simulation3D3V((5, 5, 5), (1.0, 1.0, 1.0), cfl=0.1)

    final, history = simulation.run(positions, velocities, charges, masses, 3)
    jax.block_until_ready(final)

    assert final["positions"].shape == (4, 3)
    assert final["electric_field"].shape == (5, 5, 5, 3)
    assert final["current_density"].shape == (5, 5, 5, 3)
    assert history["positions"].shape == (3, 4, 3)
    assert history["electric_field"].shape == (3, 5, 5, 5, 3)
    assert jnp.all(jnp.isfinite(final["electric_field"]))
    gauss = gauss_residual_3d(
        final["electric_field"], final["charge_density"], simulation.box_size
    )
    gauss_scale = jnp.max(jnp.abs(final["charge_density"] / 8.85418782e-12))
    div_b = divergence_magnetic_residual_3d(
        final["magnetic_field"], simulation.box_size
    )
    magnetic_gradient_scale = (
        jnp.max(jnp.abs(final["magnetic_field"]))
        / jnp.min(simulation.box_size / jnp.asarray(simulation.grid_shape))
    )
    assert jnp.max(jnp.abs(gauss)) / jnp.maximum(gauss_scale, 1e-30) < 2e-6
    assert jnp.max(jnp.abs(div_b)) / jnp.maximum(magnetic_gradient_scale, 1e-30) < 2e-6


def test_particle_current_drives_electric_and_magnetic_fields():
    # Coincident opposite charges give rho=0 and therefore E=0 initially, while
    # only one particle moves.  Any subsequent field must come from the
    # particle current through the self-consistent Ampere/Faraday update.
    positions = jnp.array([[0.37, 0.43, 0.51], [0.37, 0.43, 0.51]])
    velocities = jnp.array([[1e5, 2e4, 0.0], [0.0, 0.0, 0.0]])
    charges = jnp.array([1.0, -1.0])
    masses = jnp.array([1.0, 1.0])
    simulation = Simulation3D3V((5, 5, 5), (1.0, 1.0, 1.0), cfl=0.1)
    initial = simulation.initialize(positions, velocities, charges, masses)

    final = simulation.run(
        positions,
        velocities,
        charges,
        masses,
        num_steps=1,
        return_history=False,
    )
    jax.block_until_ready(final)

    assert jnp.allclose(initial["electric_field"], 0.0)
    assert jnp.linalg.norm(final["current_density"]) > 0.0
    assert jnp.linalg.norm(final["electric_field"]) > 0.0
    assert jnp.linalg.norm(final["magnetic_field"]) > 0.0


@pytest.mark.skipif(not _gpu_available(), reason="CUDA backend is not available")
def test_3d3v_end_to_end_executes_on_gpu():
    positions = jnp.array([[0.2, 0.3, 0.4], [0.7, 0.6, 0.5]])
    velocities = jnp.array([[1e4, 0.0, 0.0], [-1e4, 0.0, 0.0]])
    charges = jnp.array([-1e-19, 1e-19])
    masses = jnp.array([9.1e-31, 1.67e-27])
    simulation = Simulation3D3V((4, 4, 4), (1.0, 1.0, 1.0), cfl=0.1)

    final = simulation.run(
        positions,
        velocities,
        charges,
        masses,
        num_steps=1,
        return_history=False,
    )
    final["electric_field"].block_until_ready()

    assert next(iter(final["electric_field"].devices())).platform == "gpu"
