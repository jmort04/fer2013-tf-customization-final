"""Custom and transfer-learning CNN architectures for FER-2013."""

from typing import Tuple
import tensorflow as tf

from src.custom.components import HardSwish, ParametricSwish, ResidualConv, SqueezeExciteBlock


def _make_activation(activation: str, initial_beta: float, name: str) -> tf.keras.layers.Layer:
    """Create activation layer from 'relu', 'swish', or 'hard_swish'."""
    key = activation.strip().lower()
    if key == "relu":
        return tf.keras.layers.ReLU(name=name)
    if key in {"swish", "parametric_swish"}:
        return ParametricSwish(initial_beta=initial_beta, name=name)
    if key in {"hard_swish", "hardswish"}:
        return HardSwish(name=name)
    raise ValueError(
        f"Unsupported activation '{activation}'. Choose 'relu', 'swish', or 'hard_swish'."
    )


def _conv_stage(
    x: tf.Tensor,
    filters: int,
    num_blocks: int,
    activation: str,
    use_residual: bool,
    use_se: bool,
    se_ratio: int,
    initial_beta: float,
    stage_prefix: str,
) -> tf.Tensor:
    """Apply Conv -> BN -> Act blocks with optional ResidualConv and SqueezeExciteBlock."""
    act_key = activation.strip().lower()
    res_act = "relu" if act_key == "relu" else "swish"

    for block_idx in range(num_blocks):
        x = tf.keras.layers.Conv2D(
            filters=filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
            name=f"{stage_prefix}_conv_{block_idx + 1}",
        )(x)
        x = tf.keras.layers.BatchNormalization(
            name=f"{stage_prefix}_bn_{block_idx + 1}"
        )(x)
        x = _make_activation(
            activation=activation,
            initial_beta=initial_beta,
            name=f"{stage_prefix}_act_{block_idx + 1}",
        )(x)

    if use_residual:
        x = ResidualConv(
            filters=filters,
            kernel_size=3,
            dropout_rate=0.1,
            activation=res_act,
            name=f"{stage_prefix}_res",
        )(x)

    if use_se:
        x = SqueezeExciteBlock(
            ratio=se_ratio,
            min_channels=min(8, filters),
            name=f"{stage_prefix}_se",
        )(x)

    return x


def build_custom_cnn(
    input_shape: Tuple[int, int, int] = (48, 48, 1),
    num_classes: int = 7,
    dropout_rate: float = 0.3,
    se_ratio: int = 8,
    initial_beta: float = 1.0,
    activation: str = "swish",
    use_residual: bool = True,
    use_se: bool = True,
    name: str = "fer2013_custom_cnn",
) -> tf.keras.Model:
    """Build configurable 48x48 CNN for baseline, augmented, custom, and ablation runs."""
    inputs = tf.keras.Input(shape=input_shape, name="image")

    x = _conv_stage(
        inputs,
        filters=32,
        num_blocks=2,
        activation=activation,
        use_residual=use_residual,
        use_se=use_se,
        se_ratio=se_ratio,
        initial_beta=initial_beta,
        stage_prefix="stage1",
    )
    x = tf.keras.layers.MaxPooling2D(pool_size=2, name="stage1_pool")(x)

    x = _conv_stage(
        x,
        filters=64,
        num_blocks=2,
        activation=activation,
        use_residual=use_residual,
        use_se=use_se,
        se_ratio=se_ratio,
        initial_beta=initial_beta,
        stage_prefix="stage2",
    )
    x = tf.keras.layers.MaxPooling2D(pool_size=2, name="stage2_pool")(x)

    x = _conv_stage(
        x,
        filters=128,
        num_blocks=2,
        activation=activation,
        use_residual=use_residual,
        use_se=use_se,
        se_ratio=se_ratio,
        initial_beta=initial_beta,
        stage_prefix="stage3",
    )

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    if dropout_rate > 0.0:
        x = tf.keras.layers.Dropout(rate=dropout_rate, name="head_dropout")(x)

    outputs = tf.keras.layers.Dense(num_classes, name="logits")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name=name)


def _get_backbone(
    backbone_name: str,
    input_shape: Tuple[int, int, int],
) -> Tuple[tf.keras.Model, tf.Tensor, tf.Tensor]:
    """Instantiate a pretrained Keras backbone and return (backbone_model, preprocessed_input, raw_inputs)."""
    normalized = backbone_name.strip().lower()
    raw_inputs = tf.keras.Input(shape=input_shape, name="image")

    rescaled_0_255 = tf.keras.layers.Rescaling(
        scale=45.0, offset=127.5, name="approx_to_255"
    )(raw_inputs)
    rescaled_0_255 = tf.keras.layers.ReLU(max_value=255.0, name="clamp_255")(
        rescaled_0_255
    )

    if normalized in {"mobilenet_v2", "mobilenetv2"}:
        preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(
            rescaled_0_255
        )
        backbone = tf.keras.applications.MobileNetV2(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
        )
    elif normalized in {"efficientnet_b0", "efficientnetb0"}:
        preprocessed = tf.keras.applications.efficientnet.preprocess_input(
            rescaled_0_255
        )
        backbone = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
        )
    else:
        raise ValueError(
            f"Unsupported backbone_name '{backbone_name}'. "
            "Choose 'mobilenet_v2' or 'efficientnet_b0'."
        )

    return backbone, preprocessed, raw_inputs


def build_transfer_cnn(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 7,
    backbone_name: str = "mobilenet_v2",
    freeze_backbone: bool = True,
    dropout_rate: float = 0.3,
    se_ratio: int = 8,
    use_se: bool = True,
    name: str = "fer2013_transfer_cnn",
) -> tf.keras.Model:
    """Build a transfer-learning CNN with optional SqueezeExciteBlock refinement."""
    backbone, preprocessed, inputs = _get_backbone(backbone_name, input_shape)
    backbone.trainable = not freeze_backbone

    features = backbone(preprocessed, training=False if freeze_backbone else None)
    if use_se:
        features = SqueezeExciteBlock(
            ratio=se_ratio,
            min_channels=8,
            name="backbone_se",
        )(features)

    pooled = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(features)
    if dropout_rate > 0.0:
        pooled = tf.keras.layers.Dropout(rate=dropout_rate, name="head_dropout")(
            pooled
        )

    outputs = tf.keras.layers.Dense(num_classes, name="logits")(pooled)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name=name)