"""TensorFlow/Keras reference graph (production stack).

The runnable trainer in this repo is PyTorch. This module documents the
equivalent Keras model used in the original training job so the two
codepaths can be compared line-for-line in review.

Install extras to execute:
    pip install tensorflow
    python -c "from drive_sentinel.models.tf_keras_reference import build_keras_hybrid; build_keras_hybrid().summary()"
"""

from __future__ import annotations


def build_keras_hybrid(
    seq_len: int = 8,
    frame_size: int = 64,
    sensor_dim: int = 11,  # 9 raw channels + speed_accel_residual + sensor_missing
    visual_dim: int = 128,
    sensor_embed: int = 64,
    hidden: int = 128,
):
    """ResNet50 (frozen conv base) + TimeDistributed + LSTM + attention."""
    import tensorflow as tf
    from tensorflow.keras import layers, models

    frames = layers.Input(shape=(seq_len, frame_size, frame_size, 3), name="video")
    sensors = layers.Input(shape=(seq_len, sensor_dim), name="sensors")

    base = tf.keras.applications.ResNet50(
        include_top=False, pooling="avg", weights=None, input_shape=(frame_size, frame_size, 3)
    )
    base.trainable = False
    vis = layers.TimeDistributed(base)(frames)
    vis = layers.TimeDistributed(layers.Dense(visual_dim, activation="relu"))(vis)

    sen = layers.Dense(sensor_embed, activation="relu")(sensors)
    fused = layers.Concatenate()([vis, sen])
    seq = layers.LSTM(hidden, return_sequences=True)(fused)

    score = layers.Dense(1)(seq)
    weights = layers.Softmax(axis=1)(score)
    context = layers.Dot(axes=1)([weights, seq])
    context = layers.Lambda(lambda x: tf.squeeze(x, axis=1))(context)
    logit = layers.Dense(1, name="logit")(context)

    return models.Model(inputs=[frames, sensors], outputs=logit, name="keras_hybrid_cnn_rnn")
