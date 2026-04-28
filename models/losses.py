import tensorflow as tf
from tensorflow.keras import backend as K
from typing import Optional


class FocalLoss(tf.keras.losses.Loss):
    def __init__(
        self,
        alpha: Optional[float] = None,
        gamma: float = 2.0,
        from_logits: bool = False,
        label_smoothing: float = 0.0,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.alpha = alpha
        self.gamma = gamma
        self.from_logits = from_logits
        self.label_smoothing = label_smoothing
        
        if self.alpha is not None:
            self.alpha = tf.constant(self.alpha, dtype=tf.float32)

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, dtype=tf.float32)
        
        if self.label_smoothing > 0:
            num_classes = tf.cast(tf.shape(y_true)[-1], dtype=tf.float32)
            y_true = y_true * (1.0 - self.label_smoothing) + self.label_smoothing / num_classes
        
        if self.from_logits:
            y_pred = tf.nn.sigmoid(y_pred) if tf.shape(y_true)[-1] == 1 else tf.nn.softmax(y_pred)
        
        y_pred = tf.clip_by_value(y_pred, K.epsilon(), 1.0 - K.epsilon())
        
        if tf.shape(y_true)[-1] == 1:
            ce = - (y_true * tf.math.log(y_pred) + (1 - y_true) * tf.math.log(1 - y_pred))
            p_t = tf.where(y_true == 1, y_pred, 1 - y_pred)
        else:
            ce = -tf.reduce_sum(y_true * tf.math.log(y_pred), axis=-1)
            p_t = tf.reduce_sum(y_true * y_pred, axis=-1)
        
        focal_weight = tf.pow(1.0 - p_t, self.gamma)
        
        if self.alpha is not None:
            if tf.shape(y_true)[-1] == 1:
                alpha_t = tf.where(y_true == 1, self.alpha, 1.0 - self.alpha)
            else:
                alpha_t = tf.reduce_sum(y_true * self.alpha, axis=-1)
            focal_weight = focal_weight * alpha_t
        
        loss = focal_weight * ce
        
        return tf.reduce_mean(loss)

    def get_config(self):
        config = super().get_config()
        config.update({
            'alpha': self.alpha.numpy() if self.alpha is not None else None,
            'gamma': self.gamma,
            'from_logits': self.from_logits,
            'label_smoothing': self.label_smoothing
        })
        return config


class BinaryFocalLoss(tf.keras.losses.Loss):
    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        from_logits: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.alpha = alpha
        self.gamma = gamma
        self.from_logits = from_logits

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, dtype=tf.float32)
        
        if self.from_logits:
            y_pred = tf.nn.sigmoid(y_pred)
        
        y_pred = tf.clip_by_value(y_pred, K.epsilon(), 1.0 - K.epsilon())
        
        ce = - (y_true * tf.math.log(y_pred) + (1 - y_true) * tf.math.log(1 - y_pred))
        
        p_t = tf.where(y_true == 1, y_pred, 1 - y_pred)
        focal_weight = tf.pow(1.0 - p_t, self.gamma)
        
        alpha_t = tf.where(y_true == 1, self.alpha, 1.0 - self.alpha)
        
        loss = alpha_t * focal_weight * ce
        
        return tf.reduce_mean(loss)

    def get_config(self):
        config = super().get_config()
        config.update({
            'alpha': self.alpha,
            'gamma': self.gamma,
            'from_logits': self.from_logits
        })
        return config


class CategoricalFocalLoss(tf.keras.losses.Loss):
    def __init__(
        self,
        alpha: Optional[list] = None,
        gamma: float = 2.0,
        from_logits: bool = False,
        label_smoothing: float = 0.0,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.alpha = alpha
        self.gamma = gamma
        self.from_logits = from_logits
        self.label_smoothing = label_smoothing
        
        if self.alpha is not None:
            self.alpha = tf.constant(self.alpha, dtype=tf.float32)

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, dtype=tf.float32)
        
        if self.label_smoothing > 0:
            num_classes = tf.cast(tf.shape(y_true)[-1], dtype=tf.float32)
            y_true = y_true * (1.0 - self.label_smoothing) + self.label_smoothing / num_classes
        
        if self.from_logits:
            y_pred = tf.nn.softmax(y_pred, axis=-1)
        
        y_pred = tf.clip_by_value(y_pred, K.epsilon(), 1.0 - K.epsilon())
        
        ce = -tf.reduce_sum(y_true * tf.math.log(y_pred), axis=-1)
        
        p_t = tf.reduce_sum(y_true * y_pred, axis=-1)
        focal_weight = tf.pow(1.0 - p_t, self.gamma)
        
        if self.alpha is not None:
            alpha_t = tf.reduce_sum(y_true * self.alpha, axis=-1)
            focal_weight = focal_weight * alpha_t
        
        loss = focal_weight * ce
        
        return tf.reduce_mean(loss)

    def get_config(self):
        config = super().get_config()
        config.update({
            'alpha': self.alpha.numpy().tolist() if self.alpha is not None else None,
            'gamma': self.gamma,
            'from_logits': self.from_logits,
            'label_smoothing': self.label_smoothing
        })
        return config


def get_focal_loss(
    use_binary: bool = False,
    alpha: Optional[float] = 0.25,
    gamma: float = 2.0,
    from_logits: bool = False,
    label_smoothing: float = 0.0
) -> tf.keras.losses.Loss:
    if use_binary:
        return BinaryFocalLoss(alpha=alpha, gamma=gamma, from_logits=from_logits)
    else:
        return CategoricalFocalLoss(
            alpha=None,
            gamma=gamma,
            from_logits=from_logits,
            label_smoothing=label_smoothing
        )


__all__ = ['FocalLoss', 'BinaryFocalLoss', 'CategoricalFocalLoss', 'get_focal_loss']
