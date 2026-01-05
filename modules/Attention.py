

import tensorflow as tf
import tensorflow.keras.backend as K
from typing import Tuple


class attention(tf.keras.layers.Layer):

    def __init__(self, return_sequences: bool = False, dim: int = 64, **kwargs) -> None:

        self.return_sequences = return_sequences
        self.dim = dim
        super(attention, self).__init__(**kwargs)

    def build(self, input_shape: Tuple[int, int, int]) -> None:

        self.W = self.add_weight(
            name="att_weight", shape=(input_shape[-1], self.dim), initializer="normal"
        )
        self.b = self.add_weight(
            name="att_bias", shape=(input_shape[1], self.dim), initializer="zeros"
        )
        self.V = self.add_weight(name="Vatt", shape=(self.dim, 1), initializer="normal")
        super(attention, self).build(input_shape)

    def call(self, x: tf.Tensor) -> tf.Tensor:

        e = K.tanh(K.dot(x, self.W) + self.b)
        e = K.dot(e, self.V)
        a = K.softmax(e, axis=1)
        output = x * a

        if self.return_sequences:
            return output, a

        return K.sum(output, axis=1), a

    def get_config(self):
        """Returns the config of the attention layer. Useful for serialization."""

        base_config = super().get_config()
        config = {
            "return sequences": tf.keras.initializers.serialize(self.return_sequences),
            "att dim": tf.keras.initializers.serialize(self.dim),
        }
        return dict(list(base_config.items()) + list(config.items()))
