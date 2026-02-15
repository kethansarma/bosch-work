"""
TensorFlow model definitions for multimodal biometric recognition.
"""
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2


def create_iris_branch(input_shape, name_prefix=""):
    """
    Create a CNN branch for processing iris images.
    
    Args:
        input_shape: Shape of input iris images
        name_prefix: Prefix for layer names
    
    Returns:
        Keras Model for iris processing
    """
    inputs = layers.Input(shape=input_shape, name=f"{name_prefix}_input")
    
    # Convolutional layers for feature extraction
    x = layers.Conv2D(16, (3, 3), activation='relu', name=f"{name_prefix}_conv1")(inputs)
    x = layers.MaxPooling2D(name=f"{name_prefix}_pool1")(x)
    x = layers.Conv2D(32, (3, 3), activation='relu', name=f"{name_prefix}_conv2")(x)
    x = layers.MaxPooling2D(name=f"{name_prefix}_pool2")(x)
    x = layers.GlobalAveragePooling2D(name=f"{name_prefix}_gap")(x)
    
    return Model(inputs, x, name=f"{name_prefix}_branch")


def create_multimodal_model(finger_shape, iris_shape, num_classes, learning_rate=0.001):
    """
    Create the complete multimodal biometric model.
    
    Args:
        finger_shape: Shape of fingerprint images
        iris_shape: Shape of iris images
        num_classes: Number of individuals to classify
        learning_rate: Learning rate for Adam optimizer
    
    Returns:
        Compiled Keras Model
    """
    # ======================
    # Fingerprint Branch
    # ======================
    # Use MobileNetV2 as feature extractor (pretrained on ImageNet)
    base_model = MobileNetV2(
        input_shape=finger_shape,
        include_top=False,
        weights='imagenet',
        pooling='avg'
    )
    base_model.trainable = False  # Freeze pretrained weights
    
    # ======================
    # Iris Branches
    # ======================
    # Shared iris processing model (same weights for left/right)
    iris_processor = create_iris_branch(iris_shape)
    
    # Input layers for each modality
    fingerprint_input = layers.Input(shape=finger_shape, name="fingerprint_input")
    left_iris_input = layers.Input(shape=iris_shape, name="left_iris_input")
    right_iris_input = layers.Input(shape=iris_shape, name="right_iris_input")
    
    # Process each modality
    fingerprint_features = base_model(fingerprint_input)
    left_iris_features = iris_processor(left_iris_input)
    right_iris_features = iris_processor(right_iris_input)
    
    # ======================
    # Feature Fusion
    # ======================
    # Combine all features
    combined = layers.Concatenate(name="feature_concat")([
        fingerprint_features,
        left_iris_features,
        right_iris_features
    ])
    
    # ======================
    # Classification Head
    # ======================
    x = layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))(combined)
    x = layers.Dropout(0.5)(x)
    output = layers.Dense(num_classes, activation='softmax')(x)
    
    # Create complete model
    model = Model(
        inputs=[fingerprint_input, left_iris_input, right_iris_input],
        outputs=output,
        name="multimodal_biometric_model"
    )
    
    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model
