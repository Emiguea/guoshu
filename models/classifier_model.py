import numpy as np
from PIL import Image
import os
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass
from enum import Enum


class ModelType(Enum):
    MOBILENET_V2 = "mobilenet_v2"
    EFFICIENTNET_B3 = "efficientnet_b3"
    EFFICIENTNET_B4 = "efficientnet_b4"
    EFFICIENTNET_B5 = "efficientnet_b5"


@dataclass
class ModelConfig:
    model_type: ModelType
    input_size: tuple
    model_class: Callable
    preprocess_input: Callable
    decode_predictions: Callable
    model_name: str
    description: str


MODEL_CONFIGS = {
    ModelType.MOBILENET_V2: ModelConfig(
        model_type=ModelType.MOBILENET_V2,
        input_size=(224, 224),
        model_class=None,
        preprocess_input=None,
        decode_predictions=None,
        model_name="MobileNetV2",
        description="轻量级模型，速度快，适合移动端"
    ),
    ModelType.EFFICIENTNET_B3: ModelConfig(
        model_type=ModelType.EFFICIENTNET_B3,
        input_size=(300, 300),
        model_class=None,
        preprocess_input=None,
        decode_predictions=None,
        model_name="EfficientNet-B3",
        description="平衡速度和精度，适合大多数场景"
    ),
    ModelType.EFFICIENTNET_B4: ModelConfig(
        model_type=ModelType.EFFICIENTNET_B4,
        input_size=(380, 380),
        model_class=None,
        preprocess_input=None,
        decode_predictions=None,
        model_name="EfficientNet-B4",
        description="高精度模型，适合需要更高准确率的场景"
    ),
    ModelType.EFFICIENTNET_B5: ModelConfig(
        model_type=ModelType.EFFICIENTNET_B5,
        input_size=(456, 456),
        model_class=None,
        preprocess_input=None,
        decode_predictions=None,
        model_name="EfficientNet-B5",
        description="最高精度模型，推理速度较慢"
    ),
}


def get_model_info() -> Dict[str, Dict]:
    info = {}
    for model_type, config in MODEL_CONFIGS.items():
        info[model_type.value] = {
            'name': config.model_name,
            'input_size': config.input_size,
            'description': config.description
        }
    return info


class ClassifierModel:
    def __init__(self, model_type: ModelType = ModelType.EFFICIENTNET_B4):
        self.model_type = model_type
        self.config = MODEL_CONFIGS[model_type]
        self.model = None
        self.preprocess_input = None
        self.decode_predictions = None
        self.input_size = self.config.input_size
        self._is_loaded = False

    def is_loaded(self) -> bool:
        return self._is_loaded

    def get_model_name(self) -> str:
        return self.config.model_name

    def get_model_info(self) -> Dict:
        return {
            'type': self.model_type.value,
            'name': self.config.model_name,
            'input_size': self.input_size,
            'description': self.config.description
        }

    def _load_model_modules(self):
        import tensorflow as tf
        
        if self.model_type == ModelType.MOBILENET_V2:
            from tensorflow.keras.applications.mobilenet_v2 import (
                MobileNetV2,
                preprocess_input,
                decode_predictions
            )
            model_class = MobileNetV2
            
        elif self.model_type == ModelType.EFFICIENTNET_B3:
            from tensorflow.keras.applications.efficientnet import (
                EfficientNetB3,
                preprocess_input,
                decode_predictions
            )
            model_class = EfficientNetB3
            
        elif self.model_type == ModelType.EFFICIENTNET_B4:
            from tensorflow.keras.applications.efficientnet import (
                EfficientNetB4,
                preprocess_input,
                decode_predictions
            )
            model_class = EfficientNetB4
            
        elif self.model_type == ModelType.EFFICIENTNET_B5:
            from tensorflow.keras.applications.efficientnet import (
                EfficientNetB5,
                preprocess_input,
                decode_predictions
            )
            model_class = EfficientNetB5
            
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")
        
        return model_class, preprocess_input, decode_predictions

    def load_model(self, weights: str = 'imagenet') -> bool:
        if self._is_loaded:
            return True
        
        try:
            print(f"正在加载预训练模型 {self.config.model_name}...")
            print(f"模型输入尺寸: {self.input_size}")
            print(f"模型描述: {self.config.description}")
            
            model_class, preprocess_input, decode_predictions = self._load_model_modules()
            
            self.model = model_class(weights=weights)
            self.preprocess_input = preprocess_input
            self.decode_predictions = decode_predictions
            self._is_loaded = True
            
            print(f"模型 {self.config.model_name} 加载完成！")
            return True
            
        except Exception as e:
            print(f"模型加载失败: {e}")
            self._is_loaded = False
            raise

    def switch_model(self, model_type: ModelType) -> bool:
        if self.model_type == model_type and self._is_loaded:
            return True
        
        self.model_type = model_type
        self.config = MODEL_CONFIGS[model_type]
        self.input_size = self.config.input_size
        self._is_loaded = False
        self.model = None
        
        return self.load_model()

    def _translate_class_name(self, class_name: str) -> str:
        translations = {
            'banana': '香蕉',
            'apple': '苹果',
            'orange': '橙子',
            'lemon': '柠檬',
            'pineapple': '菠萝',
            'strawberry': '草莓',
            'blueberry': '蓝莓',
            'cherry': '樱桃',
            'grape': '葡萄',
            'watermelon': '西瓜',
            'peach': '桃子',
            'pear': '梨',
            'plum': '李子',
            'mango': '芒果',
            'kiwi': '猕猴桃',
            'pomegranate': '石榴',
            'coconut': '椰子',
            'fig': '无花果',
            'avocado': '牛油果',
            'tomato': '番茄',
            'cucumber': '黄瓜',
            'carrot': '胡萝卜',
            'potato': '土豆',
            'onion': '洋葱',
            'garlic': '大蒜',
            'corn': '玉米',
            'broccoli': '西兰花',
            'cauliflower': '菜花',
            'cabbage': '卷心菜',
            'lettuce': '生菜',
            'spinach': '菠菜',
            'eggplant': '茄子',
            'bell_pepper': '甜椒',
            'hot_pepper': '辣椒',
            'zucchini': '西葫芦',
            'pumpkin': '南瓜',
            'sweet_potato': '红薯',
            'beetroot': '甜菜',
            'radish': '萝卜',
            'turnip': '芜菁',
            'asparagus': '芦笋',
            'celery': '芹菜',
            'artichoke': '洋蓟',
            'mushroom': '蘑菇',
            'bean': '豆子',
            'pea': '豌豆',
            'lentil': '扁豆',
            'custard_apple': '番荔枝',
            'guava': '番石榴',
            'papaya': '木瓜',
            'passion_fruit': '百香果',
            'dragon_fruit': '火龙果',
            'lychee': '荔枝',
            'longan': '龙眼',
            'rambutan': '红毛丹',
            'durian': '榴莲',
            'mangosteen': '山竹',
            'jackfruit': '菠萝蜜',
            'star_fruit': '杨桃',
            'persimmon': '柿子',
            'cantaloupe': '哈密瓜',
            'honeydew': '白兰瓜',
            'cranberry': '蔓越莓',
            'raspberry': '覆盆子',
            'blackberry': '黑莓',
            'gooseberry': '醋栗',
            'pistachio': '开心果',
            'walnut': '核桃',
            'almond': '杏仁',
            'cashew': '腰果',
            'hazelnut': '榛子',
            'pecan': '碧根果',
            'chestnut': '栗子',
            'cocoa': '可可',
            'olive': '橄榄',
            'date': '枣',
            'fig': '无花果',
            'prune': '西梅',
            'apricot': '杏',
            'nectarine': '油桃',
            'tangerine': '橘子',
            'clementine': '克莱门氏小柑橘',
            'mandarin': '柑橘',
            'grapefruit': '柚子',
            'lime': '青柠',
            'tamarind': '罗望子',
            'kumquat': '金橘',
            'pummelo': '柚子',
            'yuzu': '柚子',
            'plantain': '大蕉',
            'soursop': '刺果番荔枝',
            'cherimoya': '番荔枝',
            'feijoa': '费约果',
            'loquat': '枇杷',
            'quince': '榅桲',
            'sapodilla': '人心果',
            'sugar_apple': '番荔枝',
            'breadfruit': '面包果',
            'cucumber': '黄瓜',
            'zucchini': '西葫芦',
            'pumpkin': '南瓜',
            'squash': '南瓜',
            'acorn_squash': '橡果南瓜',
            'butternut_squash': '奶油南瓜',
            'spaghetti_squash': '意面南瓜',
            'summer_squash': '西葫芦',
            'winter_squash': '冬南瓜',
            'cauliflower': '菜花',
            'broccoli': '西兰花',
            'brussels_sprouts': '抱子甘蓝',
            'kohlrabi': '球茎甘蓝',
            'kale': '羽衣甘蓝',
            'collard_greens': '羽衣甘蓝',
            'mustard_greens': '芥菜',
            'turnip_greens': '芜菁叶',
            'beet_greens': '甜菜叶',
            'swiss_chard': '莙荙菜',
            'arugula': '芝麻菜',
            'endive': '菊苣',
            'fennel': '茴香',
            'dandelion': '蒲公英',
            'watercress': '西洋菜',
            'bok_choy': '白菜',
            'napa_cabbage': '大白菜',
            'savoy_cabbage': '皱叶甘蓝',
            'red_cabbage': '紫甘蓝',
            'brussels_sprout': '抱子甘蓝',
            'artichoke': '洋蓟',
            'asparagus': '芦笋',
            'celery': '芹菜',
            'rhubarb': '大黄',
            'leek': '韭葱',
            'shallot': '青葱',
            'chive': '细香葱',
            'garlic': '大蒜',
            'onion': '洋葱',
            'radish': '萝卜',
            'turnip': '芜菁',
            'beet': '甜菜',
            'carrot': '胡萝卜',
            'parsnip': '欧防风',
            'sweet_potato': '红薯',
            'potato': '土豆',
            'yuca': '木薯',
            'taro': '芋头',
            'jerusalem_artichoke': '菊芋',
            'sunchoke': '菊芋',
            'jicama': '豆薯',
            'daikon': '白萝卜',
            'horseradish': '辣根',
            'wasabi': '山葵',
            'ginger': '姜',
            'turmeric': '姜黄',
            'galangal': '高良姜',
            'cardamom': '豆蔻',
            'cinnamon': '肉桂',
            'clove': '丁香',
            'nutmeg': '肉豆蔻',
            'pepper': '胡椒',
            'chili': '辣椒',
            'paprika': '辣椒粉',
            'cayenne': '卡宴辣椒',
            'jalapeno': '墨西哥辣椒',
            'habanero': '哈瓦那辣椒',
            'serrano': '塞拉诺辣椒',
            'poblano': '波布拉诺辣椒',
            'ancho': '安乔辣椒',
            'chipotle': '烟熏辣椒',
            'bell_pepper': '甜椒',
            'banana_pepper': '香蕉辣椒',
            'pepperoncini': '佩佩罗奇尼辣椒',
            'shishito': '狮子唐辛子',
            'pimiento': '甜椒',
            'cherry_pepper': '樱桃辣椒',
            'cubanelle': '古巴辣椒',
            'anaheim': '阿纳海姆辣椒',
            'new_mexico': '新墨西哥辣椒',
            'california_wonder': '加州奇迹甜椒',
            'gypsy': '吉普赛甜椒',
            'sweet_banana': '甜香蕉辣椒',
            'hungarian_wax': '匈牙利蜡辣椒',
            'lemon_drop': '柠檬滴辣椒',
            'thai_chili': '泰国辣椒',
            'bird_chili': '鸟眼辣椒',
            'tabasco': '塔巴斯科辣椒',
            'scotch_bonnet': '苏格兰帽辣椒',
            'carolina_reaper': '卡罗来纳死神辣椒',
            'trinidad_moruga': '特立尼达莫鲁加蝎子辣椒',
            'bhut_jolokia': '印度鬼椒',
            'naga_viper': '娜迦毒蛇辣椒',
            'dragon_s_breath': '龙之呼吸辣椒',
            'pepper_x': 'X辣椒',
            'apricot': '杏',
            'avocado': '牛油果',
            'banana': '香蕉',
            'blackberry': '黑莓',
            'blueberry': '蓝莓',
            'boysenberry': '博伊森莓',
            'cantaloupe': '哈密瓜',
            'cherry': '樱桃',
            'clementine': '克莱门氏小柑橘',
            'cranberry': '蔓越莓',
            'date': '枣',
            'dragonfruit': '火龙果',
            'durian': '榴莲',
            'elderberry': '接骨木果',
            'fig': '无花果',
            'gooseberry': '醋栗',
            'grape': '葡萄',
            'grapefruit': '柚子',
            'guava': '番石榴',
            'honeydew': '白兰瓜',
            'jackfruit': '菠萝蜜',
            'kiwi': '猕猴桃',
            'kumquat': '金橘',
            'lemon': '柠檬',
            'lime': '青柠',
            'lichi': '荔枝',
            'lychee': '荔枝',
            'longan': '龙眼',
            'loquat': '枇杷',
            'mandarin': '柑橘',
            'mango': '芒果',
            'mangosteen': '山竹',
            'melon': '瓜',
            'mulberry': '桑葚',
            'nectarine': '油桃',
            'orange': '橙子',
            'papaya': '木瓜',
            'passionfruit': '百香果',
            'peach': '桃子',
            'pear': '梨',
            'persimmon': '柿子',
            'pineapple': '菠萝',
            'plantain': '大蕉',
            'plum': '李子',
            'pomegranate': '石榴',
            'pomelo': '柚子',
            'quince': '榅桲',
            'raspberry': '覆盆子',
            'rambutan': '红毛丹',
            'satsuma': '萨摩蜜橘',
            'starfruit': '杨桃',
            'strawberry': '草莓',
            'tangerine': '橘子',
            'ugli_fruit': '丑橘',
            'watermelon': '西瓜',
        }
        
        class_name_lower = class_name.lower().replace('_', ' ')
        
        for eng, chn in translations.items():
            if eng in class_name_lower:
                return chn
        
        return class_name.replace('_', ' ').title()

    def preprocess_image(self, image_path: str) -> np.ndarray:
        try:
            img = Image.open(image_path).convert('RGB')
            img = img.resize(self.input_size, Image.Resampling.LANCZOS)
            img_array = np.array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = self.preprocess_input(img_array)
            return img_array
        except Exception as e:
            print(f"图像预处理失败: {e}")
            raise

    def predict(self, image_path: str, top_k: int = 5) -> List[Dict]:
        if not self._is_loaded:
            raise ValueError("模型未加载，请先调用 load_model()")
        
        processed_image = self.preprocess_image(image_path)
        predictions = self.model.predict(processed_image, verbose=0)
        decoded_predictions = self.decode_predictions(predictions, top=top_k)[0]
        
        results = []
        for i, pred in enumerate(decoded_predictions):
            class_id, class_name, confidence = pred
            results.append({
                'rank': i + 1,
                'class_id': class_id,
                'class_name': self._translate_class_name(class_name),
                'original_name': class_name,
                'confidence': float(confidence),
                'confidence_percent': f"{confidence * 100:.2f}%"
            })
        
        return results


def create_classifier(model_type: ModelType = ModelType.EFFICIENTNET_B4) -> ClassifierModel:
    return ClassifierModel(model_type=model_type)


__all__ = [
    'ClassifierModel', 
    'ModelType', 
    'ModelConfig', 
    'MODEL_CONFIGS',
    'get_model_info',
    'create_classifier'
]
