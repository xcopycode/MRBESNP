import tensorflow as tf
import numpy as np
from tensorflow.keras.layers import Layer, Bidirectional
from tensorflow.keras import activations


class ESNP(Layer):
    """Echo State Neural P System (ESNP) Layer
    Implementation of reservoir computing with ESNP dynamics.
    """
    
    def __init__(self, units, output_units, alpha, beta,
                 spectral_radius=0.9, sparsity=0.1, scale_in=0.1,
                 activation='tanh', output_activation=None, go_backwards=False,
                 return_state=False, return_sequences=True, **kwargs):
        """Initialize ESNP layer
        
        Args:
            units: Number of reservoir neurons
            output_units: Dimension of output layer
            alpha: Leakage rate for state update
            beta: Input scaling factor
            spectral_radius: Spectral radius for reservoir weight matrix
            sparsity: Sparsity ratio for reservoir connections
            scale_in: Scaling factor for input weights initialization
            activation: Activation function for reservoir (default: 'tanh')
            output_activation: Activation function for output (optional)
            go_backwards: Process sequence in reverse order
            return_state: Whether to return the last state
            return_sequences: Whether to return full sequence or last output
        """
        super().__init__(**kwargs)
        self.units = units
        self.output_units = output_units
        self.alpha = alpha
        self.beta = beta
        self.spectral_radius = spectral_radius
        self.sparsity = sparsity
        self.scale_in = scale_in
        self.activation = activations.get(activation)
        self.output_activation = activations.get(output_activation)
        self.go_backwards = go_backwards
        self.return_sequences = return_sequences
        self.static_seq_length = None  # Track static sequence length
        self.return_state = return_state

    def build(self, input_shape):
        """Build the layer and initialize weights
        
        Args:
            input_shape: Shape of input tensor
        """
        self.static_seq_length = input_shape[1]  # Record static sequence length
        
        input_dim = input_shape[-1]

        # Input weight matrix (units, input_dim)
        self.W_in = self.add_weight(
            name='W_in',
            shape=(self.units, input_dim),
            initializer=tf.keras.initializers.RandomUniform(
                minval=-self.scale_in, maxval=self.scale_in),
            trainable=False
        )

        # Reservoir weight matrix (with sparsity and spectral radius adjustment)
        W_init = np.random.uniform(-0.5, 0.5, (self.units, self.units))
        mask = np.random.rand(*W_init.shape) > self.sparsity
        W_init[mask] = 0

        # Spectral radius adjustment
        eigenvalues = np.linalg.eigvals(W_init)
        spectral_radius_W = np.max(np.abs(eigenvalues))
        W_adj = W_init * (self.spectral_radius / spectral_radius_W)

        self.W = self.add_weight(
            name='W',
            shape=(self.units, self.units),
            initializer=tf.constant_initializer(W_adj),
            trainable=False
        )

        # Output weights
        self.W_out_u = self.add_weight(
            name='W_out_u',
            shape=(input_dim, self.output_units),
            initializer='glorot_uniform',
            trainable=True
        )
        self.W_out_h = self.add_weight(
            name='W_out_h',
            shape=(self.units, self.output_units),
            initializer='glorot_uniform',
            trainable=True
        )

    def call(self, inputs):
        """Forward pass of ESNP layer
        
        Args:
            inputs: Input tensor of shape (batch_size, sequence_length, input_dim)
            
        Returns:
            Output tensor of shape (batch_size, sequence_length, output_units) 
            or (batch_size, output_units) depending on return_sequences
        """
        # Process sequence in reverse if specified
        if self.go_backwards:
            inputs = tf.reverse(inputs, axis=[1])

        batch_size = tf.shape(inputs)[0]
        seq_length = inputs.shape[1] or tf.shape(inputs)[1]  # Prefer static length

        # Initialize hidden state
        hidden_state = tf.zeros((batch_size, self.units))
        outputs = tf.TensorArray(tf.float32, size=seq_length)

        # Process sequence step by step
        for t in range(seq_length):
            x_t = inputs[:, t, :]
            
            # State update equation
            input_term = tf.matmul(x_t, self.W_in, transpose_b=True)
            combined = input_term + self.beta * hidden_state
            activated = self.activation(combined)
            hidden_state = self.alpha * hidden_state + tf.matmul(activated, self.W, transpose_b=True)

            # Output generation
            y_t = tf.matmul(x_t, self.W_out_u) + tf.matmul(hidden_state, self.W_out_h)
            if self.output_activation:
                y_t = self.output_activation(y_t)
            outputs = outputs.write(t, y_t)

        # Format output
        if self.return_sequences:
            output = tf.transpose(outputs.stack(), [1, 0, 2])
        else:
            output = outputs.read(seq_length - 1)

        # Enforce static shape for compatibility
        if self.static_seq_length and self.return_sequences:
            output.set_shape([None, self.static_seq_length, self.output_units])

        return output

    def get_config(self):
        """Get layer configuration for serialization
        
        Returns:
            Dictionary of layer configuration
        """
        config = super().get_config()
        config.update({
            'units': self.units,
            'output_units': self.output_units,
            'alpha': self.alpha,
            'beta': self.beta,
            'spectral_radius': self.spectral_radius,
            'sparsity': self.sparsity,
            'scale_in': self.scale_in,
            'activation': activations.serialize(self.activation),
            'output_activation': activations.serialize(self.output_activation),
            'return_sequences': self.return_sequences,
            'go_backwards': self.go_backwards,
            'return_state': self.return_state,
        })
        return config


# Example usage
if __name__ == '__main__':
    # Simulate input (batch=32, seq_len=20, features=128)
    x = tf.keras.Input(shape=(20, 128))

    # Bidirectional configuration
    processed = Bidirectional(
        ESNP(units=64, output_units=64,
             alpha=0.1, beta=0.5,
             spectral_radius=0.95, sparsity=0.1,
             return_sequences=True),
        merge_mode='concat'
    )(x)

    # Build and summarize model
    model = tf.keras.Model(inputs=x, outputs=processed)
    print(model.summary())

    # Test forward pass
    test_input = tf.random.normal((32, 20, 128))
    output = model(test_input)
    print("Output shape:", output.shape)  # Expected: (32, 20, 128)