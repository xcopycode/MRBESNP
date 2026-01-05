"""
MRBESNP-Net: Multi-scale Bidirectional Echo State Neural P Network
A deep learning model for ECG signal classification
"""

from modules.ESNP import *
from modules.Attention import *

import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras.layers import (
    Conv1D,
    Input,
    Dense,
    ReLU,
    BatchNormalization,
    Add,
    Bidirectional,
    Dropout,
    GlobalAveragePooling1D,
    Concatenate
)
from tensorflow.keras.models import Model


# ============================================================================
# Custom Layer Definitions
# ============================================================================

class ConvSNP(tf.keras.layers.Layer):
    """
    Convolutional SNP Layer
    Implements the ConvSNP operation: BN -> ReLU -> Conv1D
    """
    def __init__(self, filters, kernel_size, strides=1, padding="same", **kwargs):
        super(ConvSNP, self).__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        
        # Build sublayers
        self.bn = BatchNormalization()
        self.relu = ReLU()
        self.conv = Conv1D(
            filters=filters,
            kernel_size=kernel_size,
            strides=strides,
            padding=padding
        )
    
    def call(self, inputs, training=False):
        x = self.bn(inputs, training=training)
        x = self.relu(x)
        x = self.conv(x)
        return x
    
    def get_config(self):
        config = super(ConvSNP, self).get_config()
        config.update({
            'filters': self.filters,
            'kernel_size': self.kernel_size,
            'strides': self.strides,
            'padding': self.padding
        })
        return config


class LConvSNP(tf.keras.layers.Layer):
    """
    Linear Convolutional SNP Layer
    Equivalent to standard Conv1D with identity activation
    Used for dimension matching in skip connections
    """
    def __init__(self, filters, kernel_size, strides=1, padding="same", **kwargs):
        super(LConvSNP, self).__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        
        self.conv = Conv1D(
            filters=filters,
            kernel_size=kernel_size,
            strides=strides,
            padding=padding
        )
    
    def call(self, inputs):
        return self.conv(inputs)
    
    def get_config(self):
        config = super(LConvSNP, self).get_config()
        config.update({
            'filters': self.filters,
            'kernel_size': self.kernel_size,
            'strides': self.strides,
            'padding': self.padding
        })
        return config


# ============================================================================
# Basic Building Blocks
# ============================================================================

def bn_relu(inputs: tf.Tensor) -> tf.Tensor:
    """Batch normalization followed by ReLU activation"""
    bn = BatchNormalization()(inputs)
    relu = ReLU()(bn)
    return relu


def residual_block(
    x: tf.Tensor, 
    downsample: bool, 
    filters: int, 
    kernel_size: int = 8
) -> tf.Tensor:
    """
    Residual SNP Block with skip connection
    
    Args:
        x: Input tensor
        downsample: Whether to downsample temporal dimension
        filters: Number of output channels
        kernel_size: Convolution kernel size
    
    Returns:
        Output tensor after residual processing
    """
    # Main path: First ConvSNP (with optional downsampling)
    y = ConvSNP(
        filters=filters,
        kernel_size=kernel_size,
        strides=(1 if not downsample else 2),
        padding="same"
    )(y)
    
    # Main path: Second ConvSNP (with dropout)
    y = Dropout(0.3)(y)
    y = ConvSNP(
        filters=filters,
        kernel_size=kernel_size,
        strides=1,
        padding="same"
    )(y)
    
    # Skip connection: Adjust dimensions if downsampling
    if downsample:
        x = LConvSNP(
            filters=filters,
            kernel_size=1,
            strides=2,
            padding="same"
        )(x)
    
    # Residual connection
    out = Add()([x, y])
    out = bn_relu(out)
    return out


def multiscale_block(x, output_filters):
    """
    Multi-scale SNP feature extraction block
    
    Args:
        x: Input tensor
        output_filters: Number of output filters after fusion
    
    Returns:
        Multi-scale fused features
    """
    # Parallel branches with different kernel sizes
    branch1 = LConvSNP(filters=output_filters//2, kernel_size=3, padding='same')(x)
    branch2 = LConvSNP(filters=output_filters//2, kernel_size=5, padding='same')(x)
    branch3 = LConvSNP(filters=output_filters//2, kernel_size=7, padding='same')(x)
    
    # Concatenate multi-scale features
    merged = Concatenate(axis=-1)([branch1, branch2, branch3])
    
    # Feature fusion with 1x1 convolution
    merged = LConvSNP(filters=output_filters, kernel_size=1, padding='same')(merged)
    return merged


# ============================================================================
# Main Model Architecture
# ============================================================================

def build_my_net(config, classes) -> tf.keras.Model:
    """
    Build the complete MRBESNP model
    
    Args:
        config: Configuration object containing model parameters
        classes: Number of output classes
    
    Returns:
        Compiled Keras model
    """
    # Input layer: (batch, leads, signal_len, 1)
    inputs = Input(shape=(config.input_channels, config.signal_len, 1), batch_size=None)
    
    # ========== Beat Level Processing ==========
    # Reshape for beat-level processing
    x = K.reshape(inputs, (-1, config.beat_len, 1))
    
    # Block 1: Multi-scale + Residual SNP
    x = multiscale_block(x, output_filters=32)
    x = residual_block(x, downsample=True, filters=32)
    
    # Block 2: Multi-scale + Residual SNP
    x = multiscale_block(x, output_filters=64)
    x = residual_block(x, downsample=True, filters=64)
    
    # Block 3: Multi-scale + Residual SNP
    x = multiscale_block(x, output_filters=128)
    x = residual_block(x, downsample=True, filters=128)
    
    # Beat-level attention
    x, _ = attention(name="beat_att")(x)
    
    # ========== Rhythm Level Processing ==========
    # Reshape for rhythm-level processing
    x = K.reshape(x, (-1, int(config.signal_len / config.beat_len), 128))
    
    # Bi-directional ESNP for temporal modeling
    x = Bidirectional(
        ESNP(units=config.esnp_units, 
             output_units=config.esnp_units,
             alpha=0.1, 
             beta=1.0,
             spectral_radius=0.9, 
             sparsity=0.1,
             return_sequences=True),
        merge_mode='concat'
    )(x)
    
    # Rhythm-level attention
    x, _ = attention(name="rhythm_att")(x)
    
    # ========== Channel Level Processing ==========
    # Reshape for channel-level processing
    x = K.reshape(x, (-1, config.input_channels, 128))
    
    # Channel feature extraction
    x = ConvSNP(filters=64, kernel_size=7, padding="same")(x)
    x = bn_relu(x)
    x = ConvSNP(filters=32, kernel_size=5, padding="same")(x)
    
    # Channel-level attention
    x, _ = attention(name="channel_att")(x)
    
    # ========== Output Layer ==========
    outputs = Dense(classes, activation="sigmoid")(x)
    
    # Build model
    model = Model(inputs=inputs, outputs=outputs, name="MBESNP-Net")
    
    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=["accuracy", tf.keras.metrics.AUC(multi_label=True)],
    )
    
    # Print model summary
    model.summary()
    
    return model


# ============================================================================
# Configuration Class
# ============================================================================

class ModelConfig:
    """Configuration class for MRBESNP model parameters"""
    def __init__(self):
        self.input_channels = 12      # Number of ECG leads
        self.signal_len = 1000        # Signal length in samples
        self.beat_len = 100           # Beat segment length
        self.esnp_units = 64          # ESNP reservoir size


# ============================================================================
# Main Execution
# ============================================================================

if __name__ == "__main__":
    # Example usage
    config = ModelConfig()
    num_classes = 4  # Number of ECG rhythm classes
    
    print("Building MRBESNP model...")
    model = build_my_net(config, num_classes)
    
    print(f"\nModel built successfully!")
    print(f"Model name: {model.name}")
    print(f"Input shape: {model.input_shape}")
    print(f"Output shape: {model.output_shape}")