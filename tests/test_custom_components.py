"""Unit, gradient-flow, streaming metric, and serialization tests for custom components."""

from pathlib import Path
import numpy as np
import tensorflow as tf

from src.custom.components import (
    CategoricalFocalLoss,
    HardSwish,
    LabelSmoothingCrossEntropy,
    MacroF1Score,
    ParametricSwish,
    ResidualConv,
    SqueezeExciteBlock,
    TopKAccuracy,
)


def test_parametric_swish_shape_dtype_and_gradients() -> None:
    layer = ParametricSwish(initial_beta=1.0)
    x = tf.random.normal((2, 8, 8, 4), seed=42)

    with tf.GradientTape() as tape:
        y = layer(x)
        loss = tf.reduce_mean(y)

    grads = tape.gradient(loss, layer.trainable_weights)
    assert y.shape == x.shape
    assert y.dtype == tf.float32
    assert len(grads) == 1
    assert grads[0] is not None
    assert tf.reduce_all(tf.math.is_finite(grads[0]))


def test_hard_swish_shape_dtype_and_gradients() -> None:
    layer = HardSwish()
    x = tf.constant([-4.0, -3.0, -1.0, 0.0, 1.0, 3.0, 4.0], dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(x)
        y = layer(x)
        loss = tf.reduce_sum(y)

    grads = tape.gradient(loss, x)
    assert y.shape == x.shape
    assert y.dtype == tf.float32
    assert grads is not None
    assert tf.reduce_all(tf.math.is_finite(grads))


def test_residual_conv_shape_gradients_and_serialization(tmp_path: Path) -> None:
    channels = 16
    inp = tf.keras.Input(shape=(16, 16, channels))
    out = ResidualConv(filters=channels, dropout_rate=0.1, activation="swish")(inp)
    model = tf.keras.Model(inp, out)

    x = tf.random.normal((2, 16, 16, channels), seed=7)
    with tf.GradientTape() as tape:
        preds = model(x, training=True)
        loss = tf.reduce_mean(tf.square(preds))

    grads = tape.gradient(loss, model.trainable_weights)
    assert preds.shape == (2, 16, 16, channels)
    assert preds.dtype == tf.float32
    assert len(grads) > 0
    assert all(g is not None and tf.reduce_all(tf.math.is_finite(g)) for g in grads)

    save_path = tmp_path / "res_conv_model.keras"
    model.save(save_path)
    reloaded = tf.keras.models.load_model(save_path)
    assert np.allclose(
        model(x, training=False).numpy(),
        reloaded(x, training=False).numpy(),
        atol=1e-5,
    )


def test_squeeze_excite_block_shape_dtype_and_gradients() -> None:
    block = SqueezeExciteBlock(ratio=4, min_channels=4)
    x = tf.random.normal((2, 8, 8, 16), seed=42)

    with tf.GradientTape() as tape:
        y = block(x)
        loss = tf.reduce_mean(y)

    grads = tape.gradient(loss, block.trainable_weights)
    assert y.shape == x.shape
    assert y.dtype == tf.float32
    assert len(grads) > 0
    assert all(g is not None and tf.reduce_all(tf.math.is_finite(g)) for g in grads)


def test_label_smoothing_ce_and_top_k_accuracy() -> None:
    loss_fn = LabelSmoothingCrossEntropy(
        num_classes=7, epsilon=0.1, from_logits=True, reduction="none"
    )
    y_true = tf.constant([0, 2, 4, 6], dtype=tf.int32)
    logits = tf.constant(
        [
            [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
        ],
        dtype=tf.float32,
    )

    per_sample_loss = loss_fn(y_true, logits)
    assert per_sample_loss.shape == (4,)
    assert tf.reduce_all(tf.math.is_finite(per_sample_loss))

    top1 = TopKAccuracy(k=1)
    top5 = TopKAccuracy(k=5)
    top1.update_state(y_true[:2], logits[:2])
    top1.update_state(y_true[2:], logits[2:])
    top5.update_state(y_true, logits)

    assert np.isclose(float(top1.result().numpy()), 1.0)
    assert np.isclose(float(top5.result().numpy()), 1.0)

    top1.reset_state()
    assert float(top1.result().numpy()) == 0.0


def test_categorical_focal_loss_shape_and_gradients() -> None:
    loss_fn = CategoricalFocalLoss(
        num_classes=7,
        gamma=2.0,
        alpha=0.25,
        label_smoothing=0.05,
        from_logits=True,
        reduction="none",
    )
    logits = tf.Variable(tf.random.normal((4, 7), seed=42), dtype=tf.float32)
    y_true = tf.constant([0, 1, 3, 6], dtype=tf.int32)

    with tf.GradientTape() as tape:
        per_sample = loss_fn(y_true, logits)
        reduced = tf.reduce_mean(per_sample)

    grads = tape.gradient(reduced, logits)
    assert per_sample.shape == (4,)
    assert tf.math.is_finite(reduced)
    assert grads is not None
    assert tf.reduce_all(tf.math.is_finite(grads))


def test_macro_f1_score_streaming_and_reset() -> None:
    metric = MacroF1Score(num_classes=7)
    y_true_1 = tf.constant([0, 1, 2, 3], dtype=tf.int32)
    y_pred_1 = tf.one_hot([0, 1, 2, 0], depth=7, dtype=tf.float32)
    y_true_2 = tf.constant([4, 5, 6, 3], dtype=tf.int32)
    y_pred_2 = tf.one_hot([4, 5, 6, 3], depth=7, dtype=tf.float32)

    metric.update_state(y_true_1, y_pred_1)
    metric.update_state(y_true_2, y_pred_2)
    score = float(metric.result().numpy())
    assert 0.0 <= score <= 1.0

    metric.reset_state()
    assert float(metric.result().numpy()) == 0.0


def test_custom_components_serialization_roundtrip(tmp_path: Path) -> None:
    inp = tf.keras.Input(shape=(8, 8, 8))
    x = ParametricSwish(initial_beta=1.2)(inp)
    x = HardSwish()(x)
    x = ResidualConv(filters=8, dropout_rate=0.0, activation="relu", initial_log_alpha=-1.0)(x)
    x = SqueezeExciteBlock(ratio=4, min_channels=4)(x)
    out = tf.keras.layers.GlobalAveragePooling2D()(x)
    out = tf.keras.layers.Dense(7)(out)
    model = tf.keras.Model(inp, out)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=CategoricalFocalLoss(num_classes=7, from_logits=True),
        metrics=[MacroF1Score(num_classes=7), TopKAccuracy(k=1), TopKAccuracy(k=5)],
    )

    sample_x = tf.random.normal((2, 8, 8, 8), seed=42)
    sample_y = tf.constant([1, 4], dtype=tf.int32)
    model.train_on_batch(sample_x, sample_y)
    before = model(sample_x, training=False).numpy()

    model_path = tmp_path / "full_custom_model.keras"
    model.save(model_path)
    reloaded = tf.keras.models.load_model(model_path)
    after = reloaded(sample_x, training=False).numpy()

    assert np.allclose(before, after, atol=1e-5)