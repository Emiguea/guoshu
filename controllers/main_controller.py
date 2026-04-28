import os
from typing import List, Dict, Optional, Callable
from models import (
    DataModel, 
    ClassifierModel, 
    ModelType, 
    get_model_info,
    MaturityAnalyzer,
    MaturityLevel,
    MaturityResult,
)


class MainController:
    def __init__(
        self, 
        data_model: DataModel, 
        classifier_model: ClassifierModel,
        maturity_analyzer: Optional[MaturityAnalyzer] = None
    ):
        self.data_model = data_model
        self.classifier_model = classifier_model
        self.maturity_analyzer = maturity_analyzer or MaturityAnalyzer()
        
        self.current_image_path: Optional[str] = None
        self.current_results: Optional[List[Dict]] = None
        self.current_maturity_result: Optional[MaturityResult] = None
        
        self._on_recognition_start: Optional[Callable] = None
        self._on_recognition_complete: Optional[Callable] = None
        self._on_recognition_error: Optional[Callable] = None
        self._on_maturity_complete: Optional[Callable] = None

    def set_callbacks(
        self,
        on_start: Optional[Callable] = None,
        on_complete: Optional[Callable] = None,
        on_error: Optional[Callable] = None,
        on_maturity_complete: Optional[Callable] = None,
    ) -> None:
        self._on_recognition_start = on_start
        self._on_recognition_complete = on_complete
        self._on_recognition_error = on_error
        self._on_maturity_complete = on_maturity_complete

    def is_model_loaded(self) -> bool:
        return self.classifier_model.is_loaded()

    def load_classifier_model(self) -> bool:
        return self.classifier_model.load_model()

    def set_current_image(self, image_path: str) -> bool:
        if os.path.exists(image_path):
            self.current_image_path = image_path
            self.current_results = None
            self.current_maturity_result = None
            return True
        return False

    def get_current_image(self) -> Optional[str]:
        return self.current_image_path

    def get_current_results(self) -> Optional[List[Dict]]:
        return self.current_results

    def get_current_maturity_result(self) -> Optional[MaturityResult]:
        return self.current_maturity_result

    def recognize_image(self, top_k: int = 5) -> List[Dict]:
        if not self.current_image_path:
            raise ValueError("未选择图片")
        
        if not os.path.exists(self.current_image_path):
            raise FileNotFoundError(f"图片文件不存在: {self.current_image_path}")
        
        if self._on_recognition_start:
            self._on_recognition_start()
        
        try:
            results = self.classifier_model.predict(self.current_image_path, top_k=top_k)
            self.current_results = results
            
            if results:
                best_result = results[0]
                fruit_name = best_result['class_name']
                
                maturity_result = self.analyze_maturity(self.current_image_path, fruit_name)
                self.current_maturity_result = maturity_result
                
                self.data_model.add_record(
                    self.current_image_path,
                    best_result['class_name'],
                    best_result['confidence']
                )
            
            if self._on_recognition_complete:
                self._on_recognition_complete(results)
            
            return results
            
        except Exception as e:
            if self._on_recognition_error:
                self._on_recognition_error(str(e))
            raise

    def analyze_maturity(self, image_path: str, fruit_name: str = None) -> MaturityResult:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图片文件不存在: {image_path}")
        
        result = self.maturity_analyzer.analyze(image_path, fruit_name)
        
        if self._on_maturity_complete:
            self._on_maturity_complete(result)
        
        return result

    def get_supported_fruits(self) -> List[str]:
        return list(self.maturity_analyzer.rules.keys())

    def get_all_history_records(self) -> List[Dict]:
        return self.data_model.get_all_records()

    def search_history_records(
        self,
        keyword: str = "",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> List[Dict]:
        return self.data_model.search_records(keyword, start_date, end_date)

    def delete_history_record(self, record_id: int) -> bool:
        return self.data_model.delete_record(record_id)

    def delete_history_records(self, record_ids: List[int]) -> int:
        return self.data_model.delete_records(record_ids)

    def clear_all_history_records(self) -> int:
        return self.data_model.clear_all_records()

    def get_history_record_count(self) -> int:
        return self.data_model.get_record_count()

    def image_exists(self, image_path: str) -> bool:
        return os.path.exists(image_path)

    def get_image_basename(self, image_path: str) -> str:
        return os.path.basename(image_path)

    def get_current_model_info(self) -> Dict:
        return self.classifier_model.get_model_info()

    def get_available_models(self) -> Dict:
        return get_model_info()

    def switch_model(self, model_type: ModelType) -> bool:
        return self.classifier_model.switch_model(model_type)

    def switch_model_by_name(self, model_name: str) -> bool:
        model_type_map = {
            'mobilenet_v2': ModelType.MOBILENET_V2,
            'efficientnet_b3': ModelType.EFFICIENTNET_B3,
            'efficientnet_b4': ModelType.EFFICIENTNET_B4,
            'efficientnet_b5': ModelType.EFFICIENTNET_B5,
        }
        
        model_name_lower = model_name.lower().replace('-', '_')
        if model_name_lower in model_type_map:
            return self.switch_model(model_type_map[model_name_lower])
        
        raise ValueError(f"未知的模型名称: {model_name}，可用模型: {list(model_type_map.keys())}")

    def get_last_timestamp(self) -> Optional[str]:
        return self.data_model.get_last_timestamp()

    def get_last_record(self) -> Optional[Dict]:
        return self.data_model.get_last_record()

    def add_record_with_timestamp(
        self,
        image_path: str,
        predicted_class: str,
        confidence: float,
        timestamp: Optional[str] = None
    ) -> int:
        return self.data_model.add_record(
            image_path, 
            predicted_class, 
            confidence, 
            timestamp
        )
