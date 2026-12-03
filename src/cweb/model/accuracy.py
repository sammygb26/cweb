
import jax
import jax.numpy as jnp

@jax.jit
def accuracy(labels : jax.Array, predicted_labels : jax.Array) -> jax.Array:
    """
    Calculates the accuracy given some labels and predicted labels.

    Args:
        labels (jax.Array)           : A tensor of labels (...) which are index numbers.
        predicted_labels (jax.Array) : A tensor of predicted labels (...) which are index numbers.

    Returns:
        jax.Array : The accuracy (mean of label equality).
    """
    return jnp.mean(labels == predicted_labels)
