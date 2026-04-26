import numpy as np
from PIL import Image
import os


def get_model():
    import tensorflow as tf
    from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
    
    class ImageClassifier:
        def __init__(self):
            self.model = None
            self.preprocess_input = preprocess_input
            self.decode_predictions = decode_predictions
            self.input_size = (224, 224)
            self._load_model()

        def _load_model(self):
            try:
                print("正在加载预训练模型 MobileNetV2...")
                self.model = MobileNetV2(weights='imagenet')
                print("模型加载完成！")
            except Exception as e:
                print(f"模型加载失败: {e}")
                raise

        def preprocess_image(self, image_path):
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

        def predict(self, image_path, top_k=5):
            if self.model is None:
                raise ValueError("模型未加载")
            
            processed_image = self.preprocess_image(image_path)
            predictions = self.model.predict(processed_image, verbose=0)
            decoded_predictions = self.decode_predictions(predictions, top=top_k)[0]
            
            results = []
            for pred in decoded_predictions:
                class_id, class_name, confidence = pred
                results.append({
                    'class_id': class_id,
                    'class_name': self._translate_class_name(class_name),
                    'confidence': float(confidence),
                    'confidence_percent': f"{confidence * 100:.2f}%"
                })
            
            return results

        def _translate_class_name(self, class_name):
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
            }
            
            class_name_lower = class_name.lower().replace('_', ' ')
            
            for eng, chn in translations.items():
                if eng in class_name_lower:
                    return chn
            
            return class_name.replace('_', ' ').title()

    return ImageClassifier()


def create_classifier():
    return get_model()


if __name__ == "__main__":
    classifier = create_classifier()
    print("分类器初始化成功！")
