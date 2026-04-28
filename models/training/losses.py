import tensorflow as tf
from tensorflow.keras import losses, backend as K
from typing import Optional, Dict, Tuple, List
import numpy as np


class LabelSmoothingCrossEntropy(losses.Loss):
    def __init__(
        self,
        smoothing: float = 0.1,
        num_classes: Optional[int] = None,
        from_logits: bool = False,
        reduction: str = losses.Reduction.AUTO,
        name: str = "label_smoothing_cross_entropy",
    ):
        super().__init__(reduction=reduction, name=name)
        self.smoothing = smoothing
        self.num_classes = num_classes
        self.from_logits = from_logits
        self.epsilon = K.epsilon()

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true = tf.cast(y_true, y_pred.dtype)
        
        num_classes = self.num_classes
        if num_classes is None:
            if len(y_pred.shape) > 1 and y_pred.shape[-1] is not None:
                num_classes = y_pred.shape[-1]
            else:
                num_classes = tf.shape(y_pred)[-1]
        
        y_true = K.one_hot(tf.argmax(y_true, axis=-1), num_classes)
        
        smoothing = tf.cast(self.smoothing, y_pred.dtype)
        num_classes = tf.cast(num_classes, y_pred.dtype)
        
        y_true_smoothed = y_true * (1 - smoothing) + smoothing / num_classes
        
        if not self.from_logits:
            y_pred = tf.clip_by_value(y_pred, self.epsilon, 1 - self.epsilon)
            log_pred = tf.math.log(y_pred)
        else:
            log_pred = y_pred
        
        cross_entropy = -tf.reduce_sum(y_true_smoothed * log_pred, axis=-1)
        
        return cross_entropy

    def get_config(self) -> Dict:
        config = super().get_config()
        config.update({
            'smoothing': self.smoothing,
            'num_classes': self.num_classes,
            'from_logits': self.from_logits,
        })
        return config


class ContrastiveLoss(losses.Loss):
    def __init__(
        self,
        margin: float = 0.5,
        temperature: float = 0.07,
        reduction: str = losses.Reduction.AUTO,
        name: str = "contrastive_loss",
    ):
        super().__init__(reduction=reduction, name=name)
        self.margin = margin
        self.temperature = temperature

    def call(self, y_true: tf.Tensor, y_pred: Tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:
        if isinstance(y_pred, (list, tuple)):
            z1, z2 = y_pred
        else:
            raise ValueError("y_pred should be a tuple of (z1, z2)")
        
        z1 = tf.math.l2_normalize(z1, axis=-1)
        z2 = tf.math.l2_normalize(z2, axis=-1)
        
        y_true = tf.cast(y_true, tf.float32)
        
        distances = tf.sqrt(
            tf.maximum(
                tf.reduce_sum(tf.square(z1 - z2), axis=-1),
                K.epsilon()
            )
        )
        
        same_class_loss = y_true * tf.square(distances)
        
        different_class_loss = (1 - y_true) * tf.square(
            tf.maximum(self.margin - distances, 0.0)
        )
        
        loss = same_class_loss + different_class_loss
        
        return tf.reduce_mean(loss)

    def get_config(self) -> Dict:
        config = super().get_config()
        config.update({
            'margin': self.margin,
            'temperature': self.temperature,
        })
        return config


class SupConLoss(losses.Loss):
    def __init__(
        self,
        temperature: float = 0.1,
        base_temperature: float = 0.1,
        contrast_mode: str = "all",
        reduction: str = losses.Reduction.AUTO,
        name: str = "sup_con_loss",
    ):
        super().__init__(reduction=reduction, name=name)
        self.temperature = temperature
        self.base_temperature = base_temperature
        self.contrast_mode = contrast_mode

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        batch_size = tf.shape(y_pred)[0]
        
        y_true = tf.reshape(y_true, [-1])
        y_true = tf.cast(y_true, tf.int32)
        
        features = tf.math.l2_normalize(y_pred, axis=1)
        
        if len(features.shape) > 2:
            features = tf.reshape(features, [batch_size, -1])
        
        mask = tf.cast(
            tf.equal(tf.expand_dims(y_true, 0), tf.expand_dims(y_true, 1)),
            tf.float32
        )
        
        anchor_dot_contrast = tf.matmul(features, features, transpose_b=True)
        anchor_dot_contrast = anchor_dot_contrast / self.temperature
        
        logits_max = tf.reduce_max(anchor_dot_contrast, axis=1, keepdims=True)
        logits = anchor_dot_contrast - logits_max
        
        logits_mask = tf.ones_like(mask) - tf.eye(batch_size, dtype=tf.float32)
        mask = mask * logits_mask
        
        exp_logits = tf.exp(logits) * logits_mask
        log_prob = logits - tf.math.log(
            tf.reduce_sum(exp_logits, axis=1, keepdims=True) + K.epsilon()
        )
        
        mean_log_prob_pos = tf.reduce_sum(
            mask * log_prob, axis=1
        ) / tf.maximum(tf.reduce_sum(mask, axis=1), K.epsilon())
        
        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        
        return tf.reduce_mean(loss)

    def get_config(self) -> Dict:
        config = super().get_config()
        config.update({
            'temperature': self.temperature,
            'base_temperature': self.base_temperature,
            'contrast_mode': self.contrast_mode,
        })
        return config


class TripletLoss(losses.Loss):
    def __init__(
        self,
        margin: float = 0.3,
        squared: bool = False,
        reduction: str = losses.Reduction.AUTO,
        name: str = "triplet_loss",
    ):
        super().__init__(reduction=reduction, name=name)
        self.margin = margin
        self.squared = squared

    def call(self, y_true: tf.Tensor, y_pred: Tuple[tf.Tensor, tf.Tensor, tf.Tensor]) -> tf.Tensor:
        if isinstance(y_pred, (list, tuple)) and len(y_pred) == 3:
            anchor, positive, negative = y_pred
        else:
            raise ValueError("y_pred should be a tuple of (anchor, positive, negative)")
        
        anchor = tf.math.l2_normalize(anchor, axis=-1)
        positive = tf.math.l2_normalize(positive, axis=-1)
        negative = tf.math.l2_normalize(negative, axis=-1)
        
        pos_dist = self._pairwise_distance(anchor, positive)
        neg_dist = self._pairwise_distance(anchor, negative)
        
        if self.squared:
            loss = tf.maximum(pos_dist - neg_dist + self.margin, 0.0)
        else:
            pos_dist_sqrt = tf.sqrt(tf.maximum(pos_dist, K.epsilon()))
            neg_dist_sqrt = tf.sqrt(tf.maximum(neg_dist, K.epsilon()))
            loss = tf.maximum(pos_dist_sqrt - neg_dist_sqrt + self.margin, 0.0)
        
        return tf.reduce_mean(loss)

    def _pairwise_distance(self, a: tf.Tensor, b: tf.Tensor) -> tf.Tensor:
        return tf.reduce_sum(tf.square(a - b), axis=-1)

    def get_config(self) -> Dict:
        config = super().get_config()
        config.update({
            'margin': self.margin,
            'squared': self.squared,
        })
        return config


class CombinedLoss(losses.Loss):
    def __init__(
        self,
        num_classes: int,
        label_smoothing: float = 0.1,
        contrastive_weight: float = 0.3,
        contrastive_temperature: float = 0.07,
        contrastive_margin: float = 0.5,
        use_contrastive: bool = True,
        use_supcon: bool = False,
        supcon_weight: float = 0.4,
        supcon_temperature: float = 0.1,
        from_logits: bool = False,
        reduction: str = losses.Reduction.AUTO,
        name: str = "combined_loss",
    ):
        super().__init__(reduction=reduction, name=name)
        
        self.num_classes = num_classes
        self.label_smoothing = label_smoothing
        self.contrastive_weight = contrastive_weight
        self.contrastive_temperature = contrastive_temperature
        self.contrastive_margin = contrastive_margin
        self.use_contrastive = use_contrastive
        self.use_supcon = use_supcon
        self.supcon_weight = supcon_weight
        self.supcon_temperature = supcon_temperature
        self.from_logits = from_logits
        
        self.ce_loss = LabelSmoothingCrossEntropy(
            smoothing=label_smoothing,
            num_classes=num_classes,
            from_logits=from_logits,
            reduction='none'
        )
        
        if use_contrastive:
            self.contrastive_loss = ContrastiveLoss(
                margin=contrastive_margin,
                temperature=contrastive_temperature,
                reduction='none'
            )
        
        if use_supcon:
            self.supcon_loss = SupConLoss(
                temperature=supcon_temperature,
                reduction='none'
            )

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        if isinstance(y_pred, (list, tuple)):
            if len(y_pred) == 2:
                logits, features = y_pred
            elif len(y_pred) == 1:
                logits = y_pred[0]
                features = None
            else:
                logits = y_pred
                features = None
        else:
            logits = y_pred
            features = None
        
        ce_loss = self.ce_loss(y_true, logits)
        total_loss = ce_loss
        
        if features is not None and self.use_contrastive and self.use_supcon:
            batch_size = tf.shape(features)[0]
            half_batch = batch_size // 2
            
            if half_batch > 0:
                features_1 = features[:half_batch]
                features_2 = features[half_batch:]
                y_true_1 = y_true[:half_batch]
                y_true_2 = y_true[half_batch:]
                
                y_same = tf.cast(
                    tf.equal(
                        tf.argmax(y_true_1, axis=-1),
                        tf.argmax(y_true_2, axis=-1)
                    ),
                    tf.float32
                )
                
                cont_loss = self.contrastive_loss(y_same, (features_1, features_2))
                total_loss = total_loss[:half_batch] + self.contrastive_weight * cont_loss
        
        if features is not None and self.use_supcon:
            try:
                sc_loss = self.supcon_loss(y_true, features)
                total_loss = total_loss + self.supcon_weight * sc_loss
            except Exception:
                pass
        
        return tf.reduce_mean(total_loss)

    def get_config(self) -> Dict:
        config = super().get_config()
        config.update({
            'num_classes': self.num_classes,
            'label_smoothing': self.label_smoothing,
            'contrastive_weight': self.contrastive_weight,
            'contrastive_temperature': self.contrastive_temperature,
            'contrastive_margin': self.contrastive_margin,
            'use_contrastive': self.use_contrastive,
            'use_supcon': self.use_supcon,
            'supcon_weight': self.supcon_weight,
            'supcon_temperature': self.supcon_temperature,
            'from_logits': self.from_logits,
        })
        return config


class ConfusingClassAwareLoss(losses.Loss):
    def __init__(
        self,
        num_classes: int,
        confusing_pairs: Dict[Tuple[int, int], float],
        base_loss: Optional[losses.Loss] = None,
        confusing_weight: float = 2.0,
        label_smoothing: float = 0.1,
        from_logits: bool = False,
        reduction: str = losses.Reduction.AUTO,
        name: str = "confusing_class_aware_loss",
    ):
        super().__init__(reduction=reduction, name=name)
        
        self.num_classes = num_classes
        self.confusing_pairs = confusing_pairs
        self.confusing_weight = confusing_weight
        self.label_smoothing = label_smoothing
        self.from_logits = from_logits
        
        self.base_loss = base_loss or LabelSmoothingCrossEntropy(
            smoothing=label_smoothing,
            num_classes=num_classes,
            from_logits=from_logits,
            reduction='none'
        )
        
        self._build_confusing_matrix()

    def _build_confusing_matrix(self):
        self.confusing_matrix = tf.ones((self.num_classes, self.num_classes), dtype=tf.float32)
        
        indices = []
        weights = []
        
        for (true_class, pred_class), weight in self.confusing_pairs.items():
            if 0 <= true_class < self.num_classes and 0 <= pred_class < self.num_classes:
                indices.append([true_class, pred_class])
                weights.append(self.confusing_weight * weight)
        
        if indices:
            indices_tensor = tf.constant(indices, dtype=tf.int64)
            weights_tensor = tf.constant(weights, dtype=tf.float32)
            
            self.confusing_matrix = tf.tensor_scatter_nd_update(
                self.confusing_matrix,
                indices_tensor,
                weights_tensor
            )

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        base_loss = self.base_loss(y_true, y_pred)
        
        y_true_indices = tf.argmax(y_true, axis=-1)
        y_pred_indices = tf.argmax(y_pred, axis=-1)
        
        true_classes = tf.cast(y_true_indices, tf.int32)
        pred_classes = tf.cast(y_pred_indices, tf.int32)
        
        batch_size = tf.shape(true_classes)[0]
        gather_indices = tf.stack([
            tf.range(batch_size),
            true_classes,
            pred_classes
        ], axis=1)
        
        confusing_weights = tf.ones(batch_size, dtype=tf.float32)
        
        is_wrong = tf.not_equal(true_classes, pred_classes)
        
        for (true_class, conf_class), weight in self.confusing_pairs.items():
            mask = tf.logical_and(
                tf.equal(true_classes, true_class),
                tf.equal(pred_classes, conf_class)
            )
            confusing_weights = tf.where(
                mask,
                self.confusing_weight * weight,
                confusing_weights
            )
        
        weighted_loss = base_loss * confusing_weights
        
        return tf.reduce_mean(weighted_loss)

    def get_config(self) -> Dict:
        config = super().get_config()
        config.update({
            'num_classes': self.num_classes,
            'confusing_pairs': self.confusing_pairs,
            'confusing_weight': self.confusing_weight,
            'label_smoothing': self.label_smoothing,
            'from_logits': self.from_logits,
        })
        return config


def create_label_smoothing_loss(
    num_classes: int,
    smoothing: float = 0.1,
    from_logits: bool = False
) -> LabelSmoothingCrossEntropy:
    return LabelSmoothingCrossEntropy(
        smoothing=smoothing,
        num_classes=num_classes,
        from_logits=from_logits
    )


def create_combined_loss(
    num_classes: int,
    label_smoothing: float = 0.1,
    use_contrastive: bool = True,
    contrastive_weight: float = 0.3,
    use_supcon: bool = False,
    supcon_weight: float = 0.4,
    from_logits: bool = False
) -> CombinedLoss:
    return CombinedLoss(
        num_classes=num_classes,
        label_smoothing=label_smoothing,
        contrastive_weight=contrastive_weight,
        use_contrastive=use_contrastive,
        use_supcon=use_supcon,
        supcon_weight=supcon_weight,
        from_logits=from_logits
    )


__all__ = [
    'LabelSmoothingCrossEntropy',
    'ContrastiveLoss',
    'TripletLoss',
    'SupConLoss',
    'CombinedLoss',
    'ConfusingClassAwareLoss',
    'create_label_smoothing_loss',
    'create_combined_loss',
]
