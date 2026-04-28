import os
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.preprocessing import image_dataset_from_directory
from typing import Dict, List, Optional, Tuple, Callable
import numpy as np
from pathlib import Path

from .config import (
    DataConfig,
    CONFUSING_CLASS_PAIRS,
    DEFAULT_CONFUSING_PAIRS,
)


class DataAugmentation:
    def __init__(
        self,
        image_size: Tuple[int, int] = (300, 300),
        rotation_range: float = 20.0,
        zoom_range: float = 0.2,
        horizontal_flip: bool = True,
        vertical_flip: bool = False,
        brightness_range: Tuple[float, float] = (0.8, 1.2),
        contrast_range: Tuple[float, float] = (0.8, 1.2),
    ):
        self.image_size = image_size
        self.rotation_range = rotation_range
        self.zoom_range = zoom_range
        self.horizontal_flip = horizontal_flip
        self.vertical_flip = vertical_flip
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        
        self._build_augmentation_layers()

    def _build_augmentation_layers(self):
        aug_layers = []
        
        if self.rotation_range > 0:
            aug_layers.append(layers.RandomRotation(
                factor=self.rotation_range / 360.0
            ))
        
        if self.zoom_range > 0:
            aug_layers.append(layers.RandomZoom(
                height_factor=(-self.zoom_range, self.zoom_range),
                width_factor=(-self.zoom_range, self.zoom_range)
            ))
        
        if self.horizontal_flip:
            aug_layers.append(layers.RandomFlip("horizontal"))
        
        if self.vertical_flip:
            aug_layers.append(layers.RandomFlip("vertical"))
        
        aug_layers.append(layers.RandomTranslation(
            height_factor=0.1,
            width_factor=0.1
        ))
        
        self.augmentation = tf.keras.Sequential(aug_layers, name="data_augmentation")

    def __call__(self, image: tf.Tensor, training: bool = False) -> tf.Tensor:
        if training:
            return self.augmentation(image, training=True)
        return image

    def apply_color_jitter(self, image: tf.Tensor) -> tf.Tensor:
        if self.brightness_range is not None:
            delta = tf.random.uniform(
                [],
                self.brightness_range[0] - 1.0,
                self.brightness_range[1] - 1.0
            )
            image = tf.image.adjust_brightness(image, delta)
        
        if self.contrast_range is not None:
            factor = tf.random.uniform(
                [],
                self.contrast_range[0],
                self.contrast_range[1]
            )
            image = tf.image.adjust_contrast(image, factor)
        
        image = tf.image.random_hue(image, max_delta=0.1)
        image = tf.image.random_saturation(image, lower=0.8, upper=1.2)
        
        return tf.clip_by_value(image, 0.0, 1.0)


class ConfusingClassSampler:
    def __init__(
        self,
        class_names: List[str],
        confusing_class_pairs: Dict[Tuple[str, str], float] = None,
        sampling_weight: float = 2.0,
    ):
        self.class_names = class_names
        self.class_to_idx = {name: i for i, name in enumerate(class_names)}
        self.num_classes = len(class_names)
        
        self.confusing_pairs = confusing_class_pairs or {}
        self.sampling_weight = sampling_weight
        
        self._build_class_weights()

    def _build_class_weights(self):
        self.class_weights = np.ones(self.num_classes, dtype=np.float32)
        
        for (class_a, class_b), weight in self.confusing_pairs.items():
            if class_a in self.class_to_idx and class_b in self.class_to_idx:
                idx_a = self.class_to_idx[class_a]
                idx_b = self.class_to_idx[class_b]
                self.class_weights[idx_a] = max(
                    self.class_weights[idx_a],
                    self.sampling_weight * weight
                )
                self.class_weights[idx_b] = max(
                    self.class_weights[idx_b],
                    self.sampling_weight * weight
                )

    def get_sample_weights(
        self,
        labels: tf.Tensor,
        class_counts: Optional[Dict[int, int]] = None
    ) -> tf.Tensor:
        labels_np = labels.numpy() if hasattr(labels, 'numpy') else labels
        
        sample_weights = np.take(self.class_weights, labels_np)
        
        if class_counts is not None:
            total_samples = sum(class_counts.values())
            inverse_weights = {}
            for cls, count in class_counts.items():
                if count > 0:
                    inverse_weights[cls] = total_samples / (count * self.num_classes)
            
            for i, label in enumerate(labels_np):
                if label in inverse_weights:
                    sample_weights[i] *= inverse_weights[label]
        
        return tf.convert_to_tensor(sample_weights, dtype=tf.float32)

    def get_confusing_class_indices(self) -> Dict[int, List[int]]:
        confusing_indices = {}
        
        for (class_a, class_b), weight in self.confusing_pairs.items():
            if class_a in self.class_to_idx and class_b in self.class_to_idx:
                idx_a = self.class_to_idx[class_a]
                idx_b = self.class_to_idx[class_b]
                
                if idx_a not in confusing_indices:
                    confusing_indices[idx_a] = []
                confusing_indices[idx_a].append(idx_b)
                
                if idx_b not in confusing_indices:
                    confusing_indices[idx_b] = []
                confusing_indices[idx_b].append(idx_a)
        
        return confusing_indices


class ContrastivePairGenerator:
    def __init__(
        self,
        image_size: Tuple[int, int] = (300, 300),
        augmentation: Optional[DataAugmentation] = None,
    ):
        self.image_size = image_size
        self.augmentation = augmentation or DataAugmentation(image_size=image_size)

    def generate_pair(
        self,
        image: tf.Tensor,
        label: tf.Tensor
    ) -> Tuple[Tuple[tf.Tensor, tf.Tensor], tf.Tensor]:
        view_1 = self.augmentation(image, training=True)
        view_2 = self.augmentation(image, training=True)
        
        return (view_1, view_2), label

    def generate_triplet(
        self,
        anchor: tf.Tensor,
        positive: tf.Tensor,
        negative: tf.Tensor,
        label: tf.Tensor
    ) -> Tuple[Tuple[tf.Tensor, tf.Tensor, tf.Tensor], tf.Tensor]:
        anchor_aug = self.augmentation(anchor, training=True)
        positive_aug = self.augmentation(positive, training=True)
        negative_aug = self.augmentation(negative, training=True)
        
        return (anchor_aug, positive_aug, negative_aug), label


class FruitDataLoader:
    def __init__(
        self,
        data_dir: str,
        config: Optional[DataConfig] = None,
        class_names: Optional[List[str]] = None,
        preprocess_func: Optional[Callable] = None,
    ):
        self.data_dir = Path(data_dir)
        self.config = config or DataConfig()
        self.class_names = class_names
        self.preprocess_func = preprocess_func
        
        self.train_dataset: Optional[tf.data.Dataset] = None
        self.val_dataset: Optional[tf.data.Dataset] = None
        self.test_dataset: Optional[tf.data.Dataset] = None
        
        self.class_counts: Dict[int, int] = {}
        self.num_classes = 0
        
        self.augmentation = DataAugmentation(
            image_size=self.config.image_size,
            rotation_range=self.config.augment_rotation_range,
            zoom_range=self.config.augment_zoom_range,
            horizontal_flip=self.config.augment_horizontal_flip,
            vertical_flip=self.config.augment_vertical_flip,
            brightness_range=self.config.augment_brightness_range,
            contrast_range=self.config.augment_contrast_range,
        )
        
        self._load_datasets()

    def _load_datasets(self):
        data_dir_str = str(self.data_dir)
        
        if not self.data_dir.exists():
            raise ValueError(f"数据目录不存在: {self.data_dir}")
        
        try:
            self.train_dataset = image_dataset_from_directory(
                data_dir_str,
                validation_split=self.config.val_split + self.config.test_split,
                subset="training",
                seed=42,
                image_size=self.config.image_size,
                batch_size=None,
                class_names=self.class_names,
            )
            
            val_test_split = self.config.test_split / (self.config.val_split + self.config.test_split)
            
            remaining_dataset = image_dataset_from_directory(
                data_dir_str,
                validation_split=self.config.val_split + self.config.test_split,
                subset="validation",
                seed=42,
                image_size=self.config.image_size,
                batch_size=None,
                class_names=self.class_names,
            )
            
            remaining_size = len(list(remaining_dataset))
            test_size = int(remaining_size * val_test_split)
            
            self.test_dataset = remaining_dataset.take(test_size)
            self.val_dataset = remaining_dataset.skip(test_size)
            
        except Exception:
            train_dir = self.data_dir / "train"
            val_dir = self.data_dir / "val"
            test_dir = self.data_dir / "test"
            
            if train_dir.exists() and val_dir.exists():
                self.train_dataset = image_dataset_from_directory(
                    str(train_dir),
                    image_size=self.config.image_size,
                    batch_size=None,
                    class_names=self.class_names,
                )
                
                self.val_dataset = image_dataset_from_directory(
                    str(val_dir),
                    image_size=self.config.image_size,
                    batch_size=None,
                    class_names=self.class_names,
                )
                
                if test_dir.exists():
                    self.test_dataset = image_dataset_from_directory(
                        str(test_dir),
                        image_size=self.config.image_size,
                        batch_size=None,
                        class_names=self.class_names,
                    )
            else:
                raise ValueError(f"无法加载数据目录: {self.data_dir}")
        
        self.class_names = self.train_dataset.class_names
        self.num_classes = len(self.class_names)
        
        self._calculate_class_counts()
        self._prepare_datasets()

    def _calculate_class_counts(self):
        if self.train_dataset is None:
            return
        
        self.class_counts = {i: 0 for i in range(self.num_classes)}
        
        for image, label in self.train_dataset:
            label_int = int(label) if hasattr(label, 'numpy') else int(label)
            self.class_counts[label_int] += 1

    def _prepare_datasets(self):
        if self.train_dataset is not None:
            self.train_dataset = self.train_dataset.map(
                self._preprocess_for_training,
                num_parallel_calls=self.config.num_parallel_calls
            )
            self.train_dataset = self.train_dataset.shuffle(
                buffer_size=1000,
                seed=42
            )
            self.train_dataset = self.train_dataset.batch(
                self.config.batch_size,
                drop_remainder=True
            )
            self.train_dataset = self.train_dataset.prefetch(
                buffer_size=self.config.prefetch_buffer_size
            )
        
        if self.val_dataset is not None:
            self.val_dataset = self.val_dataset.map(
                self._preprocess_for_validation,
                num_parallel_calls=self.config.num_parallel_calls
            )
            self.val_dataset = self.val_dataset.batch(self.config.batch_size)
            self.val_dataset = self.val_dataset.prefetch(
                buffer_size=self.config.prefetch_buffer_size
            )
        
        if self.test_dataset is not None:
            self.test_dataset = self.test_dataset.map(
                self._preprocess_for_validation,
                num_parallel_calls=self.config.num_parallel_calls
            )
            self.test_dataset = self.test_dataset.batch(self.config.batch_size)

    def _preprocess_for_training(
        self,
        image: tf.Tensor,
        label: tf.Tensor
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        image = tf.cast(image, tf.float32) / 255.0
        
        image = self.augmentation(image, training=True)
        
        if self.preprocess_func is not None:
            image = self.preprocess_func(image)
        
        label = tf.one_hot(label, depth=self.num_classes)
        
        return image, label

    def _preprocess_for_validation(
        self,
        image: tf.Tensor,
        label: tf.Tensor
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        image = tf.cast(image, tf.float32) / 255.0
        
        if self.preprocess_func is not None:
            image = self.preprocess_func(image)
        
        label = tf.one_hot(label, depth=self.num_classes)
        
        return image, label

    def get_class_weights(self) -> Dict[int, float]:
        total = sum(self.class_counts.values())
        
        class_weights = {}
        for cls, count in self.class_counts.items():
            if count > 0:
                class_weights[cls] = total / (self.num_classes * count)
            else:
                class_weights[cls] = 1.0
        
        return class_weights

    def get_train_dataset(self) -> Optional[tf.data.Dataset]:
        return self.train_dataset

    def get_val_dataset(self) -> Optional[tf.data.Dataset]:
        return self.val_dataset

    def get_test_dataset(self) -> Optional[tf.data.Dataset]:
        return self.test_dataset

    def get_sample_counts(self) -> Dict[str, int]:
        counts = {}
        
        if self.train_dataset:
            counts['train'] = sum(self.class_counts.values())
        
        if self.val_dataset:
            counts['val'] = len(list(self.val_dataset.unbatch()))
        
        if self.test_dataset:
            counts['test'] = len(list(self.test_dataset.unbatch()))
        
        return counts


def create_data_pipeline(
    data_dir: str,
    image_size: Tuple[int, int] = (300, 300),
    batch_size: int = 32,
    val_split: float = 0.2,
    test_split: float = 0.1,
    use_augmentation: bool = True,
    preprocess_func: Optional[Callable] = None,
) -> FruitDataLoader:
    config = DataConfig(
        image_size=image_size,
        batch_size=batch_size,
        val_split=val_split,
        test_split=test_split,
        use_data_augmentation=use_augmentation,
    )
    
    return FruitDataLoader(
        data_dir=data_dir,
        config=config,
        preprocess_func=preprocess_func,
    )


__all__ = [
    'DataAugmentation',
    'ConfusingClassSampler',
    'ContrastivePairGenerator',
    'FruitDataLoader',
    'create_data_pipeline',
]
