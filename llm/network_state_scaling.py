"""Convert Equation (4)'s state to the checkpoint's input layout and scale it."""
import tensorflow as tf

CHECKPOINT_FEATURE_INDICES = (0, 1, 2, 5, 6, 7, 11, 8, 9, 10, 12, 13, 14, 3, 4)
STATE_SCALES = [100., 14., 14., 470., 90., 90.] + [1.] * 6 + [5., 10., 20.]


def scale_network_state(state):
    if state.shape.as_list()[-1] != len(STATE_SCALES):
        raise ValueError('Fixed state scaling requires the 15-dimensional state')
    checkpoint_state = tf.gather(state, CHECKPOINT_FEATURE_INDICES, axis=-1)
    return checkpoint_state / tf.constant(STATE_SCALES, dtype=state.dtype)
