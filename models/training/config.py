from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import tensorflow as tf


class FineTuningStage(Enum):
    FROZEN_BACKBONE = "frozen_backbone"
    PARTIAL_UNFROZEN = "partial_unfrozen"
    FULLY_UNFROZEN = "fully_unfrozen"


@dataclass
class LearningRateConfig:
    initial_lr: float = 1e-3
    min_lr: float = 1e-6
    warmup_epochs: int = 3
    warmup_lr: float = 1e-4
    decay_epochs: int = 20
    alpha: float = 0.01
    cycle_length: int = 10
    cycle_multiplier: float = 2.0
    
    frozen_backbone_lr: float = 1e-3
    partial_unfrozen_lr: float = 5e-4
    fully_unfrozen_lr: float = 1e-4
    backbone_lr_ratio: float = 0.1
    
    use_cosine_annealing: bool = True
    use_warmup: bool = True
    use_cyclical: bool = False


@dataclass
class DataConfig:
    image_size: Tuple[int, int] = (300, 300)
    batch_size: int = 32
    val_split: float = 0.2
    test_split: float = 0.1
    
    use_data_augmentation: bool = True
    augment_rotation_range: float = 20.0
    augment_zoom_range: float = 0.2
    augment_horizontal_flip: bool = True
    augment_vertical_flip: bool = False
    augment_brightness_range: Tuple[float, float] = (0.8, 1.2)
    augment_contrast_range: Tuple[float, float] = (0.8, 1.2)
    
    preprocess_input_func: Optional[callable] = None
    
    num_parallel_calls: int = tf.data.AUTOTUNE
    prefetch_buffer_size: int = tf.data.AUTOTUNE


@dataclass
class LossConfig:
    use_label_smoothing: bool = True
    label_smoothing: float = 0.1
    
    use_contrastive_loss: bool = True
    contrastive_weight: float = 0.3
    contrastive_temperature: float = 0.07
    contrastive_margin: float = 0.5
    
    use_triplet_loss: bool = False
    triplet_margin: float = 0.3
    triplet_weight: float = 0.2
    
    use_supcon_loss: bool = False
    supcon_temperature: float = 0.1
    supcon_weight: float = 0.4
    
    confusing_classes: Dict[str, List[str]] = field(default_factory=lambda: {
        '苹果': ['梨', '海棠果', '花红'],
        '梨': ['苹果', '海棠果', '花红'],
        '月季': ['玫瑰', '蔷薇'],
        '玫瑰': ['月季', '蔷薇'],
        '西瓜': ['哈密瓜', '甜瓜'],
        '香蕉': ['芭蕉', '大蕉'],
    })
    
    confusing_class_weight: float = 2.0
    use_confusing_class_sampling: bool = True


@dataclass
class FineTuningConfig:
    stage: FineTuningStage = FineTuningStage.FROZEN_BACKBONE
    
    freeze_backbone: bool = True
    freeze_layers: int = 0
    unfreeze_top_layers: int = 20
    
    epochs_per_stage: Dict[str, int] = field(default_factory=lambda: {
        'frozen_backbone': 15,
        'partial_unfrozen': 20,
        'fully_unfrozen': 30,
    })
    
    use_gradient_clip: bool = True
    gradient_clip_value: float = 1.0
    gradient_clip_norm: float = 1.0
    
    use_ema: bool = False
    ema_decay: float = 0.999


@dataclass
class TrainingConfig:
    project_name: str = "fruit_classifier"
    experiment_name: str = "efficientnet_b3_finetune"
    
    base_model_name: str = "efficientnet_b3"
    num_classes: int = 100
    input_shape: Tuple[int, int, int] = (300, 300, 3)
    
    random_seed: int = 42
    
    learning_rate: LearningRateConfig = field(default_factory=LearningRateConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    fine_tuning: FineTuningConfig = field(default_factory=FineTuningConfig)
    
    save_best_only: bool = True
    monitor_metric: str = "val_accuracy"
    monitor_mode: str = "max"
    
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.001
    
    log_dir: str = "./logs"
    checkpoint_dir: str = "./checkpoints"
    
    use_mixed_precision: bool = False
    use_tf_data: bool = True
    
    verbose: int = 1


CONFUSING_CLASS_PAIRS = [
    ('苹果', '梨'),
    ('梨', '苹果'),
    ('月季', '玫瑰'),
    ('玫瑰', '月季'),
    ('西瓜', '哈密瓜'),
    ('香蕉', '芭蕉'),
]


DEFAULT_CONFUSING_PAIRS = {
    ('apple', 'pear'): 1.5,
    ('pear', 'apple'): 1.5,
    ('rose', 'rose_hip'): 1.3,
    ('rose_hip', 'rose'): 1.3,
    ('watermelon', 'cantaloupe'): 1.2,
    ('cantaloupe', 'watermelon'): 1.2,
    ('banana', 'plantain'): 1.4,
    ('plantain', 'banana'): 1.4,
}


def get_default_config(num_classes: int = 100) -> TrainingConfig:
    return TrainingConfig(
        num_classes=num_classes,
        learning_rate=LearningRateConfig(),
        data=DataConfig(),
        loss=LossConfig(),
        fine_tuning=FineTuningConfig(),
    )


def get_lightweight_config(num_classes: int = 100) -> TrainingConfig:
    return TrainingConfig(
        num_classes=num_classes,
        base_model_name="mobilenet_v2",
        input_shape=(224, 224, 3),
        data=DataConfig(
            image_size=(224, 224),
            batch_size=64,
        ),
        fine_tuning=FineTuningConfig(
            epochs_per_stage={
                'frozen_backbone': 10,
                'partial_unfrozen': 15,
                'fully_unfrozen': 20,
            },
        ),
    )


def get_high_accuracy_config(num_classes: int = 100) -> TrainingConfig:
    return TrainingConfig(
        num_classes=num_classes,
        base_model_name="efficientnet_b4",
        input_shape=(380, 380, 3),
        data=DataConfig(
            image_size=(380, 380),
            batch_size=16,
        ),
        learning_rate=LearningRateConfig(
            frozen_backbone_lr=5e-4,
            partial_unfrozen_lr=2e-4,
            fully_unfrozen_lr=5e-5,
        ),
        loss=LossConfig(
            use_contrastive_loss=True,
            contrastive_weight=0.4,
            use_supcon_loss=True,
            supcon_weight=0.3,
        ),
        fine_tuning=FineTuningConfig(
            epochs_per_stage={
                'frozen_backbone': 20,
                'partial_unfrozen': 30,
                'fully_unfrozen': 50,
            },
            use_ema=True,
        ),
    )
