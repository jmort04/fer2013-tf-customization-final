"""Custom TensorFlow/Keras building blocks for facial expression recognition."""

from typing import Any, Dict, Optional
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="fer2013_custom")
class ParametricSwish(tf.keras.layers.Layer):
    """Learnable Swish activation: f(x) = x * sigmoid(beta * x)."""

    def __init__(self, initial_beta: float = 1.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.initial_beta = float(initial_beta)

    def build(self, input_shape: Any) -> None:
        self.beta = self.add_weight(
            name="beta",
            shape=(),
            initializer=tf.keras.initializers.Constant(self.initial_beta),
            trainable=True,
            dtype=tf.float32,
        )
        super().build(input_shape)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        x = tf.cast(inputs, tf.float32)
        beta = tf.cast(self.beta, tf.float32)
        return x * tf.nn.sigmoid(beta * x)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"initial_beta": self.initial_beta})
        return config


@tf.keras.utils.register_keras_serializable(package="fer2013_custom")
class HardSwish(tf.keras.layers.Layer):
    """Hard-Swish activation with explicit custom gradient for numerical stability."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    @tf.custom_gradient
    def _hard_swish_op(self, x: tf.Tensor):
        relu6_shifted = tf.nn.relu6(x + 3.0)
        y = x * relu6_shifted / 6.0

        def grad(dy: tf.Tensor):
            dy_f32 = tf.cast(dy, tf.float32)
            x_f32 = tf.cast(x, tf.float32)
            # Derivative of x * clip(x + 3, 0, 6) / 6:
            # 0 for x <= -3; 1 for x >= 3; (2*x + 3)/6 for -3 < x < 3
            middle = (2.0 * x_f32 + 3.0) / 6.0
            dx = tf.where(
                x_f32 <= -3.0,
                tf.zeros_like(x_f32),
                tf.where(x_f32 >= 3.0, tf.ones_like(x_f32), middle),
            )
            return dy_f32 * dx

        return y, grad

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        x = tf.cast(inputs, tf.float32)
        return self._hard_swish_op(x)


@tf.keras.utils.register_keras_serializable(package="fer2013_custom")
class ResidualConv(tf.keras.layers.Layer):
    """Channel-preserving residual block: y = x + exp(log_alpha) * Dropout(BN(Act(Conv(x))))."""

    def __init__(
        self,
        filters: int,
        kernel_size: int = 3,
        dropout_rate: float = 0.1,
        activation: str = "swish",
        initial_log_alpha: float = -2.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.filters = int(filters)
        self.kernel_size = int(kernel_size)
        self.dropout_rate = float(dropout_rate)
        self.activation = str(activation)
        self.initial_log_alpha = float(initial_log_alpha)

    def build(self, input_shape: Any) -> None:
        channels = input_shape[-1]
        if channels is not None and int(channels) != self.filters:
            raise ValueError(
                f"ResidualConv requires input channels ({channels}) to match filters ({self.filters})."
            )
        self.conv = tf.keras.layers.Conv2D(
            filters=self.filters,
            kernel_size=self.kernel_size,
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
            name="res_conv",
        )
        self.bn = tf.keras.layers.BatchNormalization(name="res_bn")
        self.act = tf.keras.layers.Activation(self.activation, name="res_act")
        self.drop = tf.keras.layers.Dropout(self.dropout_rate, name="res_drop")
        self.log_alpha = self.add_weight(
            name="log_alpha",
            shape=(),
            initializer=tf.keras.initializers.Constant(self.initial_log_alpha),
            trainable=True,
            dtype=tf.float32,
        )
        super().build(input_shape)

    def call(self, inputs: tf.Tensor, training: Optional[bool] = None) -> tf.Tensor:
        x = tf.cast(inputs, tf.float32)
        h = self.conv(x)
        h = self.bn(h, training=training)
        h = self.act(h)
        h = self.drop(h, training=training)
        alpha = tf.exp(tf.cast(self.log_alpha, tf.float32))
        return x + alpha * h

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "filters": self.filters,
                "kernel_size": self.kernel_size,
                "dropout_rate": self.dropout_rate,
                "activation": self.activation,
                "initial_log_alpha": self.initial_log_alpha,
            }
        )
        return config


@tf.keras.utils.register_keras_serializable(package="fer2013_custom")
class SqueezeExciteBlock(tf.keras.layers.Layer):
    """Squeeze-and-Excitation channel attention block for 4D feature maps."""

    def __init__(
        self,
        ratio: int = 8,
        min_channels: int = 8,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if ratio < 1:
            raise ValueError("ratio must be >= 1")
        self.ratio = int(ratio)
        self.min_channels = int(min_channels)

    def build(self, input_shape: Any) -> None:
        channels = input_shape[-1]
        if channels is None:
            raise ValueError("SqueezeExciteBlock requires a known channel dimension.")
        channels = int(channels)
        reduced = max(self.min_channels, channels // self.ratio)

        self.pool = tf.keras.layers.GlobalAveragePooling2D(
            data_format="channels_last", keepdims=False
        )
        self.fc_reduce = tf.keras.layers.Dense(
            reduced, activation="relu", use_bias=True, name="se_reduce"
        )
        self.fc_expand = tf.keras.layers.Dense(
            channels, activation="sigmoid", use_bias=True, name="se_expand"
        )
        super().build(input_shape)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        x = tf.cast(inputs, tf.float32)
        weights = self.pool(x)
        weights = self.fc_reduce(weights)
        weights = self.fc_expand(weights)
        weights = tf.reshape(weights, (-1, 1, 1, tf.shape(x)[-1]))
        return x * weights

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "ratio": self.ratio,
                "min_channels": self.min_channels,
            }
        )
        return config


@tf.keras.utils.register_keras_serializable(package="fer2013_custom")
class LabelSmoothingCrossEntropy(tf.keras.losses.Loss):
    """Numerically stable cross-entropy on logits with label smoothing epsilon in [0, 0.2]."""

    def __init__(
        self,
        num_classes: int = 7,
        epsilon: float = 0.1,
        from_logits: bool = True,
        name: str = "label_smoothing_ce",
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, **kwargs)
        if not (0.0 <= epsilon <= 0.2):
            raise ValueError("epsilon must be in [0.0, 0.2]")
        self.num_classes = int(num_classes)
        self.epsilon = float(epsilon)
        self.from_logits = bool(from_logits)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_ids = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        one_hot = tf.one_hot(y_ids, depth=self.num_classes, dtype=tf.float32)
        smooth_targets = (
            one_hot * (1.0 - self.epsilon)
            + self.epsilon / tf.cast(self.num_classes, tf.float32)
        )
        logits = tf.cast(y_pred, tf.float32)
        if self.from_logits:
            return tf.nn.softmax_cross_entropy_with_logits(
                labels=smooth_targets, logits=logits
            )
        probs = tf.clip_by_value(logits, 1e-7, 1.0 - 1e-7)
        probs = probs / tf.reduce_sum(probs, axis=-1, keepdims=True)
        return -tf.reduce_sum(smooth_targets * tf.math.log(probs), axis=-1)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "num_classes": self.num_classes,
                "epsilon": self.epsilon,
                "from_logits": self.from_logits,
            }
        )
        return config


@tf.keras.utils.register_keras_serializable(package="fer2013_custom")
class CategoricalFocalLoss(tf.keras.losses.Loss):
    """Multi-class focal loss from integer labels with optional label smoothing."""

    def __init__(
        self,
        num_classes: int = 7,
        gamma: float = 2.0,
        alpha: Optional[float] = 0.25,
        label_smoothing: float = 0.0,
        from_logits: bool = True,
        name: str = "categorical_focal_loss",
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.num_classes = int(num_classes)
        self.gamma = float(gamma)
        self.alpha = None if alpha is None else float(alpha)
        self.label_smoothing = float(label_smoothing)
        self.from_logits = bool(from_logits)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true_int = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_true_oh = tf.one_hot(y_true_int, depth=self.num_classes, dtype=tf.float32)

        if self.label_smoothing > 0.0:
            y_true_oh = (
                y_true_oh * (1.0 - self.label_smoothing)
                + self.label_smoothing / tf.cast(self.num_classes, tf.float32)
            )

        logits = tf.cast(y_pred, tf.float32)
        if self.from_logits:
            probs = tf.nn.softmax(logits, axis=-1)
            ce = tf.nn.softmax_cross_entropy_with_logits(
                labels=y_true_oh, logits=logits
            )
        else:
            probs = tf.clip_by_value(logits, 1e-7, 1.0 - 1e-7)
            probs = probs / tf.reduce_sum(probs, axis=-1, keepdims=True)
            ce = -tf.reduce_sum(y_true_oh * tf.math.log(probs), axis=-1)

        p_t = tf.reduce_sum(y_true_oh * probs, axis=-1)
        modulating_factor = tf.pow(1.0 - p_t, self.gamma)
        loss = modulating_factor * ce

        if self.alpha is not None:
            loss = self.alpha * loss

        return loss

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "num_classes": self.num_classes,
                "gamma": self.gamma,
                "alpha": self.alpha,
                "label_smoothing": self.label_smoothing,
                "from_logits": self.from_logits,
            }
        )
        return config


@tf.keras.utils.register_keras_serializable(package="fer2013_custom")
class MacroF1Score(tf.keras.metrics.Metric):
    """Streaming macro-averaged F1 metric for integer class predictions."""

    def __init__(
        self,
        num_classes: int = 7,
        name: str = "macro_f1",
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.num_classes = int(num_classes)
        self.tp = self.add_weight(
            name="tp",
            shape=(self.num_classes,),
            initializer="zeros",
            dtype=tf.float32,
        )
        self.fp = self.add_weight(
            name="fp",
            shape=(self.num_classes,),
            initializer="zeros",
            dtype=tf.float32,
        )
        self.fn = self.add_weight(
            name="fn",
            shape=(self.num_classes,),
            initializer="zeros",
            dtype=tf.float32,
        )

    def update_state(
        self,
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
        sample_weight: Optional[tf.Tensor] = None,
    ) -> None:
        y_true_ids = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        if y_pred.shape.rank is not None and y_pred.shape.rank > 1:
            y_pred_ids = tf.cast(tf.argmax(y_pred, axis=-1), tf.int32)
        else:
            y_pred_ids = tf.cast(tf.reshape(y_pred, [-1]), tf.int32)

        y_true_oh = tf.one_hot(y_true_ids, depth=self.num_classes, dtype=tf.float32)
        y_pred_oh = tf.one_hot(y_pred_ids, depth=self.num_classes, dtype=tf.float32)

        if sample_weight is not None:
            w = tf.cast(tf.reshape(sample_weight, [-1, 1]), tf.float32)
            y_true_oh = y_true_oh * w
            y_pred_oh = y_pred_oh * w

        batch_tp = tf.reduce_sum(y_true_oh * y_pred_oh, axis=0)
        batch_fp = tf.reduce_sum((1.0 - y_true_oh) * y_pred_oh, axis=0)
        batch_fn = tf.reduce_sum(y_true_oh * (1.0 - y_pred_oh), axis=0)

        self.tp.assign_add(batch_tp)
        self.fp.assign_add(batch_fp)
        self.fn.assign_add(batch_fn)

    def result(self) -> tf.Tensor:
        precision = tf.math.divide_no_nan(self.tp, self.tp + self.fp)
        recall = tf.math.divide_no_nan(self.tp, self.tp + self.fn)
        f1 = tf.math.divide_no_nan(2.0 * precision * recall, precision + recall)
        return tf.reduce_mean(f1)

    def reset_state(self) -> None:
        self.tp.assign(tf.zeros_like(self.tp))
        self.fp.assign(tf.zeros_like(self.fp))
        self.fn.assign(tf.zeros_like(self.fn))

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"num_classes": self.num_classes})
        return config


@tf.keras.utils.register_keras_serializable(package="fer2013_custom")
class TopKAccuracy(tf.keras.metrics.Metric):
    """Streaming Top-K accuracy metric for integer class labels and logits/probabilities."""

    def __init__(
        self,
        k: int = 1,
        name: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        metric_name = name or f"top_{int(k)}_acc"
        super().__init__(name=metric_name, **kwargs)
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = int(k)
        self.correct = self.add_weight(
            name="correct", shape=(), initializer="zeros", dtype=tf.float32
        )
        self.total = self.add_weight(
            name="total", shape=(), initializer="zeros", dtype=tf.float32
        )

    def update_state(
        self,
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
        sample_weight: Optional[tf.Tensor] = None,
    ) -> None:
        y_ids = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        preds = tf.cast(y_pred, tf.float32)
        effective_k = min(self.k, int(preds.shape[-1])) if preds.shape[-1] else self.k
        in_top_k = tf.cast(
            tf.math.in_top_k(targets=y_ids, predictions=preds, k=effective_k),
            tf.float32,
        )
        if sample_weight is not None:
            w = tf.cast(tf.reshape(sample_weight, [-1]), tf.float32)
            self.correct.assign_add(tf.reduce_sum(in_top_k * w))
            self.total.assign_add(tf.reduce_sum(w))
        else:
            self.correct.assign_add(tf.reduce_sum(in_top_k))
            self.total.assign_add(tf.cast(tf.size(y_ids), tf.float32))

    def result(self) -> tf.Tensor:
        return tf.math.divide_no_nan(self.correct, self.total)

    def reset_state(self) -> None:
        self.correct.assign(0.0)
        self.total.assign(0.0)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"k": self.k})
        return config