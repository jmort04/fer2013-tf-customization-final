"""Unit, gradient-flow, and serialization tests for FER-2013 model architectures."""

from pathlib import Path
import numpy as np
import tensorflow as tf

from src.custom.components import CategoricalFocalLoss, MacroF1Score
from src.models.architectures import build_custom_cnn, build_transfer_cnn


def test_custom_cnn_shape_gradients_and_serialization(tmp_path: Path) -> None:
    model = build_custom_cnn(input_shape=(48, 48, 1), num_classes=7)
    x = tf.random.normal((2, 48, 48, 1), seed=42)
    y = tf.constant([0, 3], dtype=tf.int32)

    with tf.GradientTape() as tape:
        logits = model(x, training=True)
        loss = tf.reduce_mean(
            tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y, logits=logits)
        )

    grads = tape.gradient(loss, model.trainable_weights)
    assert logits.shape == (2, 7)
    assert logits.dtype == tf.float32
    assert len(grads) > 0
    for g in grads:
        assert g is not None
        assert tf.reduce_all(tf.math.is_finite(g))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=CategoricalFocalLoss(num_classes=7, from_logits=True),
        metrics=[MacroF1Score(num_classes=7)],
    )
    before = model(x, training=False).numpy()

    save_path = tmp_path / "custom_cnn.keras"
    model.save(save_path)
    reloaded = tf.keras.models.load_model(save_path)
    after = reloaded(x, training=False).numpy()

    assert np.allclose(before, after, atol=1e-5)


def test_transfer_cnn_shape_and_trainable_head() -> None:
    model = build_transfer_cnn(
        input_shape=(224, 224, 3),
        num_classes=7,
        backbone_name="mobilenet_v2",
        freeze_backbone=True,
    )
    x = tf.random.normal((2, 224, 224, 3), seed=42)
    logits = model(x, training=False)

    assert logits.shape == (2, 7)
    assert logits.dtype == tf.float32
    assert len(model.trainable_weights) > 0