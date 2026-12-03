from cweb.model import accuracy

import jax.numpy as jnp

def test_accuracy_matched_expected_values():

    a = jnp.array([0, 1, 2, 3, 3, 2, 0])
    b = jnp.array([7, 3, 1, 2, 2, 0, 1])

    assert jnp.allclose(accuracy(a, b), 0.0)

    a = jnp.array([0, 1, 2, 3, 3, 2, 0])
    b = jnp.array([0, 1, 2, 3, 3, 2, 0])

    assert jnp.allclose(accuracy(a, b), 1.0)

    a = jnp.array([0, 1, 2, 3, 3, 2, 0])
    b = jnp.array([0, 1, 1, 2, 2, 2, 0])

    assert jnp.allclose(accuracy(a, b), 4.0 / 7.0)