import os
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Callable, Tuple, Any
from dataclasses import dataclass, asdict
import tensorflow as tf
from tensorflow.keras import callbacks, optimizers, layers, Model
from tensorflow.keras.applications import (
    MobileNetV2,
    EfficientNetB3,
    EfficientNetB4,
    EfficientNetB5,
)
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess

from .config import (
    TrainingConfig,
    FineTuningStage,
    LearningRateConfig,
    DEFAULT_CONFUSING_PAIRS,
)
from .losses import (
    LabelSmoothingCrossEntropy,
    CombinedLoss,
    ConfusingClassAwareLoss,
)


@dataclass
class TrainingHistory:
    stage: str
    epochs: int
    final_loss: float
    final_accuracy: float
    final_val_loss: float
    final_val_accuracy: float
    learning_rate: float
    timestamp: str
    
    def to_dict(self) -> Dict:
        return asdict(self)


class CosineAnnealingWithWarmup(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(
        self,
        initial_learning_rate: float,
        decay_steps: int,
        warmup_steps: int = 0,
        warmup_learning_rate: float = 0.0,
        min_learning_rate: float = 0.0,
        alpha: float = 0.0,
    ):
        super().__init__()
        self.initial_learning_rate = initial_learning_rate
        self.decay_steps = decay_steps
        self.warmup_steps = warmup_steps
        self.warmup_learning_rate = warmup_learning_rate
        self.min_learning_rate = min_learning_rate
        self.alpha = alpha

    def __call__(self, step: tf.Tensor) -> tf.Tensor:
        step = tf.cast(step, dtype=tf.float32)
        
        if self.warmup_steps > 0:
            warmup_steps = tf.cast(self.warmup_steps, dtype=tf.float32)
            
            def warmup_lr():
                warmup_phase = step / warmup_steps
                return (
                    self.warmup_learning_rate +
                    warmup_phase * (self.initial_learning_rate - self.warmup_learning_rate)
                )
            
            def decay_lr():
                return self._cosine_decay(step - warmup_steps)
            
            return tf.cond(step < warmup_steps, warmup_lr, decay_lr)
        else:
            return self._cosine_decay(step)

    def _cosine_decay(self, step: tf.Tensor) -> tf.Tensor:
        decay_steps = tf.cast(self.decay_steps, dtype=tf.float32)
        
        completed_fraction = step / decay_steps
        completed_fraction = tf.math.mod(completed_fraction, 1.0)
        
        cosine_decayed = 0.5 * (1.0 + tf.math.cos(
            tf.constant(3.141592653589793, dtype=tf.float32) * completed_fraction
        ))
        
        decayed = (1 - self.alpha) * cosine_decayed + self.alpha
        
        lr = self.initial_learning_rate * decayed
        
        return tf.maximum(lr, self.min_learning_rate)

    def get_config(self) -> Dict:
        return {
            'initial_learning_rate': self.initial_learning_rate,
            'decay_steps': self.decay_steps,
            'warmup_steps': self.warmup_steps,
            'warmup_learning_rate': self.warmup_learning_rate,
            'min_learning_rate': self.min_learning_rate,
            'alpha': self.alpha,
        }


class CyclicalCosineAnnealing(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(
        self,
        initial_learning_rate: float,
        cycle_length: int,
        cycle_multiplier: float = 2.0,
        min_learning_rate: float = 0.0,
    ):
        super().__init__()
        self.initial_learning_rate = initial_learning_rate
        self.cycle_length = cycle_length
        self.cycle_multiplier = cycle_multiplier
        self.min_learning_rate = min_learning_rate

    def __call__(self, step: tf.Tensor) -> tf.Tensor:
        step = tf.cast(step, dtype=tf.float32)
        
        cycle = 0
        cycle_start = 0
        current_cycle_length = tf.cast(self.cycle_length, dtype=tf.float32)
        
        while cycle_start + current_cycle_length <= step:
            cycle_start += current_cycle_length
            current_cycle_length *= self.cycle_multiplier
            cycle += 1
        
        cycle_position = (step - cycle_start) / current_cycle_length
        
        cosine_decayed = 0.5 * (1.0 + tf.math.cos(
            tf.constant(3.141592653589793, dtype=tf.float32) * cycle_position
        ))
        
        lr = self.min_learning_rate + cosine_decayed * (
            self.initial_learning_rate - self.min_learning_rate
        )
        
        return lr

    def get_config(self) -> Dict:
        return {
            'initial_learning_rate': self.initial_learning_rate,
            'cycle_length': self.cycle_length,
            'cycle_multiplier': self.cycle_multiplier,
            'min_learning_rate': self.min_learning_rate,
        }


class LayerWiseLearningRateCallback(callbacks.Callback):
    def __init__(
        self,
        base_lr: float,
        backbone_lr_ratio: float = 0.1,
        num_backbone_layers: int = 0,
    ):
        super().__init__()
        self.base_lr = base_lr
        self.backbone_lr_ratio = backbone_lr_ratio
        self.num_backbone_layers = num_backbone_layers

    def on_train_begin(self, logs=None):
        optimizer = self.model.optimizer
        if hasattr(optimizer, 'learning_rate'):
            current_lr = tf.keras.backend.get_value(optimizer.learning_rate)
            self.base_lr = current_lr


class TrainingCallback(callbacks.Callback):
    def __init__(
        self,
        on_epoch_begin: Optional[Callable] = None,
        on_epoch_end: Optional[Callable] = None,
        on_train_begin: Optional[Callable] = None,
        on_train_end: Optional[Callable] = None,
    ):
        super().__init__()
        self._on_epoch_begin = on_epoch_begin
        self._on_epoch_end = on_epoch_end
        self._on_train_begin = on_train_begin
        self._on_train_end = on_train_end

    def on_epoch_begin(self, epoch, logs=None):
        if self._on_epoch_begin:
            self._on_epoch_begin(epoch, logs or {})

    def on_epoch_end(self, epoch, logs=None):
        if self._on_epoch_end:
            self._on_epoch_end(epoch, logs or {})

    def on_train_begin(self, logs=None):
        if self._on_train_begin:
            self._on_train_begin(logs or {})

    def on_train_end(self, logs=None):
        if self._on_train_end:
            self._on_train_end(logs or {})


class ModelCheckpoint(callbacks.ModelCheckpoint):
    def __init__(
        self,
        filepath: str,
        monitor: str = 'val_accuracy',
        verbose: int = 1,
        save_best_only: bool = True,
        save_weights_only: bool = False,
        mode: str = 'max',
        **kwargs
    ):
        super().__init__(
            filepath=filepath,
            monitor=monitor,
            verbose=verbose,
            save_best_only=save_best_only,
            save_weights_only=save_weights_only,
            mode=mode,
            **kwargs
        )


class EarlyStopping(callbacks.EarlyStopping):
    def __init__(
        self,
        monitor: str = 'val_accuracy',
        min_delta: float = 0.001,
        patience: int = 10,
        verbose: int = 1,
        mode: str = 'max',
        restore_best_weights: bool = True,
        **kwargs
    ):
        super().__init__(
            monitor=monitor,
            min_delta=min_delta,
            patience=patience,
            verbose=verbose,
            mode=mode,
            restore_best_weights=restore_best_weights,
            **kwargs
        )


class FineTuningTrainer:
    def __init__(
        self,
        config: TrainingConfig,
        train_dataset: Optional[tf.data.Dataset] = None,
        val_dataset: Optional[tf.data.Dataset] = None,
        test_dataset: Optional[tf.data.Dataset] = None,
        class_names: Optional[List[str]] = None,
        class_weights: Optional[Dict[int, float]] = None,
    ):
        self.config = config
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.class_names = class_names or []
        self.class_weights = class_weights
        
        self.model: Optional[Model] = None
        self.backbone: Optional[Model] = None
        self.current_stage: FineTuningStage = FineTuningStage.FROZEN_BACKBONE
        
        self.history: Dict[str, Any] = {}
        self.training_histories: List[TrainingHistory] = []
        
        self.callbacks: List[callbacks.Callback] = []
        
        self._checkpoint_dir = Path(config.checkpoint_dir)
        self._log_dir = Path(config.log_dir)
        
        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        
        self._preprocess_func = self._get_preprocess_func()

    def _get_preprocess_func(self) -> Optional[Callable]:
        model_name = self.config.base_model_name.lower()
        
        if 'efficientnet' in model_name:
            return efficientnet_preprocess
        elif 'mobilenet' in model_name:
            return mobilenet_preprocess
        
        return None

    def _build_model(self, stage: FineTuningStage) -> Model:
        input_shape = self.config.input_shape
        num_classes = self.config.num_classes
        model_name = self.config.base_model_name.lower()
        
        inputs = layers.Input(shape=input_shape)
        
        if 'efficientnet_b3' in model_name:
            backbone = EfficientNetB3(
                include_top=False,
                weights='imagenet',
                input_shape=input_shape,
            )
        elif 'efficientnet_b4' in model_name:
            backbone = EfficientNetB4(
                include_top=False,
                weights='imagenet',
                input_shape=input_shape,
            )
        elif 'efficientnet_b5' in model_name:
            backbone = EfficientNetB5(
                include_top=False,
                weights='imagenet',
                input_shape=input_shape,
            )
        else:
            backbone = MobileNetV2(
                include_top=False,
                weights='imagenet',
                input_shape=input_shape,
            )
        
        self.backbone = backbone
        
        if stage == FineTuningStage.FROZEN_BACKBONE:
            backbone.trainable = False
        elif stage == FineTuningStage.PARTIAL_UNFROZEN:
            backbone.trainable = True
            freeze_layers = max(0, len(backbone.layers) - self.config.fine_tuning.unfreeze_top_layers)
            for layer in backbone.layers[:freeze_layers]:
                layer.trainable = False
        else:
            backbone.trainable = True
        
        x = backbone(inputs)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.5)(x)
        
        features = x
        
        outputs = layers.Dense(num_classes, activation='softmax', name='classification')(x)
        
        if self.config.loss.use_contrastive_loss or self.config.loss.use_supcon_loss:
            feature_dim = 128
            projection = layers.Dense(feature_dim, name='projection')(features)
            return Model(inputs=inputs, outputs=[outputs, projection])
        
        return Model(inputs=inputs, outputs=outputs)

    def _build_optimizer(self, stage: FineTuningStage, steps_per_epoch: int) -> optimizers.Optimizer:
        lr_config = self.config.learning_rate
        
        if stage == FineTuningStage.FROZEN_BACKBONE:
            base_lr = lr_config.frozen_backbone_lr
        elif stage == FineTuningStage.PARTIAL_UNFROZEN:
            base_lr = lr_config.partial_unfrozen_lr
        else:
            base_lr = lr_config.fully_unfrozen_lr
        
        epochs = self.config.fine_tuning.epochs_per_stage.get(stage.value, 20)
        total_steps = steps_per_epoch * epochs
        
        if lr_config.use_cosine_annealing:
            warmup_steps = steps_per_epoch * lr_config.warmup_epochs if lr_config.use_warmup else 0
            
            learning_rate = CosineAnnealingWithWarmup(
                initial_learning_rate=base_lr,
                decay_steps=total_steps,
                warmup_steps=warmup_steps,
                warmup_learning_rate=lr_config.warmup_lr,
                min_learning_rate=lr_config.min_lr,
                alpha=lr_config.alpha,
            )
        elif lr_config.use_cyclical:
            learning_rate = CyclicalCosineAnnealing(
                initial_learning_rate=base_lr,
                cycle_length=steps_per_epoch * lr_config.cycle_length,
                cycle_multiplier=lr_config.cycle_multiplier,
                min_learning_rate=lr_config.min_lr,
            )
        else:
            learning_rate = base_lr
        
        optimizer = optimizers.Adam(learning_rate=learning_rate)
        
        if self.config.fine_tuning.use_gradient_clip:
            optimizer = optimizers.Adam(
                learning_rate=learning_rate,
                clipnorm=self.config.fine_tuning.gradient_clip_norm,
                clipvalue=self.config.fine_tuning.gradient_clip_value,
            )
        
        return optimizer

    def _build_loss(self) -> Any:
        loss_config = self.config.loss
        num_classes = self.config.num_classes
        
        if loss_config.use_contrastive_loss or loss_config.use_supcon_loss:
            return CombinedLoss(
                num_classes=num_classes,
                label_smoothing=loss_config.label_smoothing if loss_config.use_label_smoothing else 0.0,
                contrastive_weight=loss_config.contrastive_weight,
                contrastive_temperature=loss_config.contrastive_temperature,
                contrastive_margin=loss_config.contrastive_margin,
                use_contrastive=loss_config.use_contrastive_loss,
                use_supcon=loss_config.use_supcon_loss,
                supcon_weight=loss_config.supcon_weight,
                supcon_temperature=loss_config.supcon_temperature,
                from_logits=False,
            )
        elif loss_config.use_label_smoothing:
            return LabelSmoothingCrossEntropy(
                smoothing=loss_config.label_smoothing,
                num_classes=num_classes,
                from_logits=False,
            )
        else:
            return 'categorical_crossentropy'

    def _build_callbacks(
        self,
        stage: FineTuningStage,
        custom_callbacks: Optional[List[callbacks.Callback]] = None,
    ) -> List[callbacks.Callback]:
        callbacks_list = []
        
        stage_name = stage.value
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        checkpoint_filepath = self._checkpoint_dir / f"{stage_name}_{timestamp}" / "model_{epoch:02d}_{val_accuracy:.4f}.keras"
        checkpoint_filepath.parent.mkdir(parents=True, exist_ok=True)
        
        checkpoint = ModelCheckpoint(
            filepath=str(checkpoint_filepath),
            monitor=self.config.monitor_metric,
            mode=self.config.monitor_mode,
            save_best_only=self.config.save_best_only,
            verbose=1,
        )
        callbacks_list.append(checkpoint)
        
        early_stopping = EarlyStopping(
            monitor=self.config.monitor_metric,
            min_delta=self.config.early_stopping_min_delta,
            patience=self.config.early_stopping_patience,
            mode=self.config.monitor_mode,
            restore_best_weights=True,
            verbose=1,
        )
        callbacks_list.append(early_stopping)
        
        log_dir = self._log_dir / f"{stage_name}_{timestamp}"
        tensorboard = callbacks.TensorBoard(
            log_dir=str(log_dir),
            histogram_freq=1,
            write_graph=True,
            write_images=True,
            update_freq='epoch',
        )
        callbacks_list.append(tensorboard)
        
        lr_scheduler = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1,
        )
        callbacks_list.append(lr_scheduler)
        
        if custom_callbacks:
            callbacks_list.extend(custom_callbacks)
        
        if self.callbacks:
            callbacks_list.extend(self.callbacks)
        
        return callbacks_list

    def train_stage(
        self,
        stage: FineTuningStage,
        train_dataset: Optional[tf.data.Dataset] = None,
        val_dataset: Optional[tf.data.Dataset] = None,
        custom_callbacks: Optional[List[callbacks.Callback]] = None,
        verbose: int = 1,
    ) -> Dict:
        train_dataset = train_dataset or self.train_dataset
        val_dataset = val_dataset or self.val_dataset
        
        if train_dataset is None:
            raise ValueError("训练数据集未提供")
        
        self.current_stage = stage
        
        print(f"\n{'='*60}")
        print(f"开始 {stage.value} 阶段训练")
        print(f"{'='*60}")
        
        if self.model is None or stage != FineTuningStage.FROZEN_BACKBONE:
            print(f"构建模型 ({stage.value} 阶段)...")
            self.model = self._build_model(stage)
        
        if stage == FineTuningStage.FROZEN_BACKBONE:
            trainable_count = sum([tf.keras.backend.count_params(p) for p in self.model.trainable_weights])
            non_trainable_count = sum([tf.keras.backend.count_params(p) for p in self.model.non_trainable_weights])
            print(f"可训练参数: {trainable_count:,}")
            print(f"冻结参数: {non_trainable_count:,}")
        
        steps_per_epoch = self._estimate_steps_per_epoch(train_dataset)
        epochs = self.config.fine_tuning.epochs_per_stage.get(stage.value, 20)
        
        optimizer = self._build_optimizer(stage, steps_per_epoch)
        loss = self._build_loss()
        
        metrics = [
            'accuracy',
            tf.keras.metrics.TopKCategoricalAccuracy(k=5, name='top_5_accuracy'),
        ]
        
        print(f"编译模型...")
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics,
        )
        
        callbacks_list = self._build_callbacks(stage, custom_callbacks)
        
        print(f"\n训练参数:")
        print(f"  阶段: {stage.value}")
        print(f"  轮数: {epochs}")
        print(f"  每轮步数: ~{steps_per_epoch}")
        
        print(f"\n开始训练...")
        
        history = self.model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=callbacks_list,
            class_weight=self.class_weights,
            verbose=verbose,
        )
        
        self.history[stage.value] = history.history
        
        final_epoch = len(history.history['accuracy']) - 1
        training_history = TrainingHistory(
            stage=stage.value,
            epochs=final_epoch + 1,
            final_loss=history.history['loss'][final_epoch],
            final_accuracy=history.history['accuracy'][final_epoch],
            final_val_loss=history.history.get('val_loss', [0])[final_epoch],
            final_val_accuracy=history.history.get('val_accuracy', [0])[final_epoch],
            learning_rate=self.config.learning_rate.frozen_backbone_lr
            if stage == FineTuningStage.FROZEN_BACKBONE
            else self.config.learning_rate.fully_unfrozen_lr,
            timestamp=datetime.now().isoformat(),
        )
        self.training_histories.append(training_history)
        
        print(f"\n{stage.value} 阶段训练完成!")
        print(f"  最终训练准确率: {training_history.final_accuracy:.4f}")
        print(f"  最终验证准确率: {training_history.final_val_accuracy:.4f}")
        
        return history.history

    def train_full_pipeline(
        self,
        custom_callbacks: Optional[List[callbacks.Callback]] = None,
        verbose: int = 1,
    ) -> Dict:
        print(f"\n{'#'*60}")
        print("开始完整的渐进式微调训练流程")
        print(f"{'#'*60}")
        
        stages = [
            FineTuningStage.FROZEN_BACKBONE,
            FineTuningStage.PARTIAL_UNFROZEN,
            FineTuningStage.FULLY_UNFROZEN,
        ]
        
        all_history = {}
        
        for stage in stages:
            history = self.train_stage(
                stage=stage,
                custom_callbacks=custom_callbacks,
                verbose=verbose,
            )
            all_history[stage.value] = history
        
        return all_history

    def evaluate(
        self,
        test_dataset: Optional[tf.data.Dataset] = None,
        verbose: int = 1,
    ) -> Dict:
        test_dataset = test_dataset or self.test_dataset
        
        if test_dataset is None:
            raise ValueError("测试数据集未提供")
        
        if self.model is None:
            raise ValueError("模型未训练或加载")
        
        print(f"\n开始模型评估...")
        
        results = self.model.evaluate(
            test_dataset,
            verbose=verbose,
            return_dict=True,
        )
        
        print(f"\n评估结果:")
        for metric_name, metric_value in results.items():
            print(f"  {metric_name}: {metric_value:.4f}")
        
        return results

    def save_model(self, filepath: str, include_optimizer: bool = True):
        if self.model is None:
            raise ValueError("模型未训练或加载")
        
        self.model.save(filepath, include_optimizer=include_optimizer)
        print(f"模型已保存到: {filepath}")
        
        if self.training_histories:
            history_file = Path(filepath).parent / "training_history.json"
            with open(history_file, 'w', encoding='utf-8') as f:
                json.dump(
                    [h.to_dict() for h in self.training_histories],
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
            print(f"训练历史已保存到: {history_file}")

    def load_model(self, filepath: str):
        custom_objects = {
            'LabelSmoothingCrossEntropy': LabelSmoothingCrossEntropy,
            'CombinedLoss': CombinedLoss,
            'CosineAnnealingWithWarmup': CosineAnnealingWithWarmup,
            'CyclicalCosineAnnealing': CyclicalCosineAnnealing,
        }
        
        self.model = tf.keras.models.load_model(
            filepath,
            custom_objects=custom_objects,
        )
        print(f"模型已从 {filepath} 加载")

    def _estimate_steps_per_epoch(self, dataset: tf.data.Dataset) -> int:
        try:
            return len(list(dataset))
        except Exception:
            return 1000

    def get_model_summary(self):
        if self.model:
            self.model.summary()

    def add_callback(self, callback: callbacks.Callback):
        self.callbacks.append(callback)


def create_fine_tuning_trainer(
    num_classes: int,
    base_model_name: str = "efficientnet_b3",
    image_size: Tuple[int, int] = (300, 300),
    train_dataset: Optional[tf.data.Dataset] = None,
    val_dataset: Optional[tf.data.Dataset] = None,
    test_dataset: Optional[tf.data.Dataset] = None,
    class_names: Optional[List[str]] = None,
    class_weights: Optional[Dict[int, float]] = None,
    use_label_smoothing: bool = True,
    label_smoothing: float = 0.1,
    use_contrastive_loss: bool = True,
    contrastive_weight: float = 0.3,
    epochs_frozen: int = 15,
    epochs_partial: int = 20,
    epochs_full: int = 30,
) -> FineTuningTrainer:
    from .config import (
        TrainingConfig,
        FineTuningConfig,
        LearningRateConfig,
        DataConfig,
        LossConfig,
    )
    
    config = TrainingConfig(
        num_classes=num_classes,
        base_model_name=base_model_name,
        input_shape=(image_size[0], image_size[1], 3),
        learning_rate=LearningRateConfig(),
        data=DataConfig(image_size=image_size),
        loss=LossConfig(
            use_label_smoothing=use_label_smoothing,
            label_smoothing=label_smoothing,
            use_contrastive_loss=use_contrastive_loss,
            contrastive_weight=contrastive_weight,
        ),
        fine_tuning=FineTuningConfig(
            epochs_per_stage={
                'frozen_backbone': epochs_frozen,
                'partial_unfrozen': epochs_partial,
                'fully_unfrozen': epochs_full,
            },
        ),
    )
    
    return FineTuningTrainer(
        config=config,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        class_names=class_names,
        class_weights=class_weights,
    )


__all__ = [
    'CosineAnnealingWithWarmup',
    'CyclicalCosineAnnealing',
    'LayerWiseLearningRateCallback',
    'TrainingCallback',
    'ModelCheckpoint',
    'EarlyStopping',
    'TrainingHistory',
    'FineTuningTrainer',
    'create_fine_tuning_trainer',
]
