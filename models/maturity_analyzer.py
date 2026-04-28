import numpy as np
from PIL import Image
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

try:
    import cv2
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False


class MaturityLevel(Enum):
    UNRIPE = "未熟"
    RIPE = "可食"
    OVERRIPE = "过熟"
    SPOILED = "变质"


@dataclass
class ColorAnalysisResult:
    dominant_colors: List[Tuple[Tuple[int, int, int], float]]
    color_ratios: Dict[str, float]
    brightness: float
    saturation: float


@dataclass
class TextureAnalysisResult:
    contrast: float
    uniformity: float
    roughness: float
    spot_ratio: float
    spot_description: str


@dataclass
class MaturityResult:
    fruit_name: str
    maturity_level: MaturityLevel
    confidence: float
    color_analysis: ColorAnalysisResult
    texture_analysis: TextureAnalysisResult
    suggestions: List[str]
    detailed_description: str
    eat_within_days: Optional[int]


FRUIT_MATURITY_RULES = {
    '香蕉': {
        'color_stages': {
            MaturityLevel.UNRIPE: {'green': (60, 100), 'yellow': (0, 20), 'brown': (0, 5)},
            MaturityLevel.RIPE: {'green': (0, 30), 'yellow': (50, 100), 'brown': (0, 20)},
            MaturityLevel.OVERRIPE: {'green': (0, 10), 'yellow': (30, 70), 'brown': (20, 50)},
            MaturityLevel.SPOILED: {'green': (0, 10), 'yellow': (0, 30), 'brown': (50, 100)},
        },
        'spot_thresholds': {
            MaturityLevel.UNRIPE: (0, 5),
            MaturityLevel.RIPE: (5, 25),
            MaturityLevel.OVERRIPE: (25, 50),
            MaturityLevel.SPOILED: (50, 100),
        },
        'suggestions': {
            MaturityLevel.UNRIPE: [
                "建议放置 2-3 天待其自然成熟",
                "可与苹果、梨等水果放在一起加速成熟",
                "当前口感较涩，不建议立即食用"
            ],
            MaturityLevel.RIPE: [
                "最佳食用时期，建议尽快享用",
                "口感香甜，风味最佳",
                "常温下可保存 2-3 天"
            ],
            MaturityLevel.OVERRIPE: [
                "已过最佳食用期，建议 1-2 天内食用",
                "甜度更高，但质地开始变软",
                "适合用于制作香蕉面包、奶昔等"
            ],
            MaturityLevel.SPOILED: [
                "已变质，不建议食用",
                "可能产生异味或有害物质",
                "建议丢弃处理"
            ],
        },
        'eat_days': {
            MaturityLevel.UNRIPE: 5,
            MaturityLevel.RIPE: 2,
            MaturityLevel.OVERRIPE: 1,
            MaturityLevel.SPOILED: 0,
        }
    },
    
    '苹果': {
        'color_stages': {
            MaturityLevel.UNRIPE: {'green': (50, 100), 'red': (0, 20), 'yellow': (0, 20)},
            MaturityLevel.RIPE: {'green': (0, 40), 'red': (30, 80), 'yellow': (10, 40)},
            MaturityLevel.OVERRIPE: {'green': (0, 20), 'red': (20, 60), 'yellow': (30, 60)},
            MaturityLevel.SPOILED: {'brown': (40, 100), 'dark': (30, 100)},
        },
        'spot_thresholds': {
            MaturityLevel.UNRIPE: (0, 3),
            MaturityLevel.RIPE: (3, 10),
            MaturityLevel.OVERRIPE: (10, 30),
            MaturityLevel.SPOILED: (30, 100),
        },
        'suggestions': {
            MaturityLevel.UNRIPE: [
                "尚未完全成熟，建议放置几天",
                "酸度较高，适合喜欢酸味的人群",
                "可与香蕉放在一起催熟"
            ],
            MaturityLevel.RIPE: [
                "成熟度适中，口感最佳",
                "酸甜适中，爽脆可口",
                "冰箱冷藏可保存 1-2 周"
            ],
            MaturityLevel.OVERRIPE: [
                "成熟度较高，质地开始变软",
                "甜度增加，酸度降低",
                "适合制作果酱、果汁"
            ],
            MaturityLevel.SPOILED: [
                "已出现腐烂迹象，不建议食用",
                "可能有霉菌生长",
                "建议丢弃"
            ],
        },
        'eat_days': {
            MaturityLevel.UNRIPE: 7,
            MaturityLevel.RIPE: 7,
            MaturityLevel.OVERRIPE: 3,
            MaturityLevel.SPOILED: 0,
        }
    },
    
    '橙子': {
        'color_stages': {
            MaturityLevel.UNRIPE: {'green': (40, 100), 'orange': (0, 30), 'yellow': (0, 20)},
            MaturityLevel.RIPE: {'green': (0, 20), 'orange': (50, 90), 'yellow': (10, 40)},
            MaturityLevel.OVERRIPE: {'green': (0, 10), 'orange': (30, 60), 'yellow': (30, 60)},
            MaturityLevel.SPOILED: {'brown': (30, 100), 'dark': (20, 100)},
        },
        'spot_thresholds': {
            MaturityLevel.UNRIPE: (0, 5),
            MaturityLevel.RIPE: (5, 15),
            MaturityLevel.OVERRIPE: (15, 40),
            MaturityLevel.SPOILED: (40, 100),
        },
        'suggestions': {
            MaturityLevel.UNRIPE: [
                "皮色偏青，成熟度较低",
                "建议放置几天待皮色转橙",
                "此时酸度较高"
            ],
            MaturityLevel.RIPE: [
                "成熟度最佳，果汁丰富",
                "酸甜适口，香气浓郁",
                "常温可保存 1-2 周，冷藏更久"
            ],
            MaturityLevel.OVERRIPE: [
                "皮色开始变黄，成熟度过高",
                "果汁开始减少，口感下降",
                "建议尽快食用"
            ],
            MaturityLevel.SPOILED: [
                "果皮出现褐色斑点或变软",
                "可能已变质，不建议食用",
                "检查是否有异味"
            ],
        },
        'eat_days': {
            MaturityLevel.UNRIPE: 10,
            MaturityLevel.RIPE: 10,
            MaturityLevel.OVERRIPE: 5,
            MaturityLevel.SPOILED: 0,
        }
    },
    
    '草莓': {
        'color_stages': {
            MaturityLevel.UNRIPE: {'green': (30, 100), 'white': (20, 80), 'red': (0, 30)},
            MaturityLevel.RIPE: {'red': (70, 100), 'green': (0, 10), 'white': (0, 20)},
            MaturityLevel.OVERRIPE: {'red': (60, 90), 'dark_red': (20, 50)},
            MaturityLevel.SPOILED: {'brown': (30, 100), 'mold': (10, 100)},
        },
        'spot_thresholds': {
            MaturityLevel.UNRIPE: (0, 5),
            MaturityLevel.RIPE: (5, 15),
            MaturityLevel.OVERRIPE: (15, 35),
            MaturityLevel.SPOILED: (35, 100),
        },
        'suggestions': {
            MaturityLevel.UNRIPE: [
                "果实偏白或带绿，尚未成熟",
                "草莓采摘后不会继续成熟",
                "建议选择更红的草莓"
            ],
            MaturityLevel.RIPE: [
                "颜色鲜红，成熟度最佳",
                "应在 1-2 天内食用",
                "草莓不易保存，建议现买现吃"
            ],
            MaturityLevel.OVERRIPE: [
                "颜色过深，开始变软",
                "应在当天内食用",
                "适合制作果酱、奶昔"
            ],
            MaturityLevel.SPOILED: [
                "出现软烂或霉斑",
                "已变质，绝对不能食用",
                "草莓极易变质，购买时仔细挑选"
            ],
        },
        'eat_days': {
            MaturityLevel.UNRIPE: 3,
            MaturityLevel.RIPE: 2,
            MaturityLevel.OVERRIPE: 1,
            MaturityLevel.SPOILED: 0,
        }
    },
    
    '西瓜': {
        'color_stages': {
            MaturityLevel.UNRIPE: {'green': (70, 100), 'pale': (0, 30)},
            MaturityLevel.RIPE: {'green': (50, 80), 'dark_green': (20, 50), 'yellow': (5, 20)},
            MaturityLevel.OVERRIPE: {'green': (30, 60), 'yellow': (20, 50), 'brown': (10, 30)},
            MaturityLevel.SPOILED: {'brown': (40, 100), 'dark': (30, 100)},
        },
        'spot_thresholds': {
            MaturityLevel.UNRIPE: (0, 10),
            MaturityLevel.RIPE: (10, 25),
            MaturityLevel.OVERRIPE: (25, 50),
            MaturityLevel.SPOILED: (50, 100),
        },
        'suggestions': {
            MaturityLevel.UNRIPE: [
                "表皮颜色偏浅，可能未成熟",
                "瓜蒂未干枯，采摘较早",
                "建议敲击听声判断（熟瓜声音沉闷）"
            ],
            MaturityLevel.RIPE: [
                "表皮纹路清晰，成熟度良好",
                "切开后应尽快食用",
                "未切开可常温保存 1-2 周"
            ],
            MaturityLevel.OVERRIPE: [
                "表皮开始变黄或出现褐斑",
                "果肉可能开始变软出水",
                "建议尽快食用"
            ],
            MaturityLevel.SPOILED: [
                "表皮软烂或有异味",
                "切开后果肉变色、发酸",
                "绝对不能食用"
            ],
        },
        'eat_days': {
            MaturityLevel.UNRIPE: 14,
            MaturityLevel.RIPE: 7,
            MaturityLevel.OVERRIPE: 3,
            MaturityLevel.SPOILED: 0,
        }
    },
    
    '葡萄': {
        'color_stages': {
            MaturityLevel.UNRIPE: {'green': (60, 100), 'pale': (0, 40)},
            MaturityLevel.RIPE: {'purple': (50, 100), 'red': (20, 60), 'green': (0, 20)},
            MaturityLevel.OVERRIPE: {'purple': (40, 80), 'dark_purple': (30, 60), 'brown': (10, 30)},
            MaturityLevel.SPOILED: {'brown': (40, 100), 'mold': (10, 100)},
        },
        'spot_thresholds': {
            MaturityLevel.UNRIPE: (0, 5),
            MaturityLevel.RIPE: (5, 15),
            MaturityLevel.OVERRIPE: (15, 35),
            MaturityLevel.SPOILED: (35, 100),
        },
        'suggestions': {
            MaturityLevel.UNRIPE: [
                "果实偏绿，成熟度较低",
                "葡萄采摘后不会继续成熟",
                "建议选择颜色更深的葡萄"
            ],
            MaturityLevel.RIPE: [
                "颜色均匀，成熟度良好",
                "应在 2-3 天内食用",
                "冰箱冷藏可延长保存期"
            ],
            MaturityLevel.OVERRIPE: [
                "颜色过深，果粒开始变软",
                "应在 1-2 天内食用",
                "适合制作葡萄干或果汁"
            ],
            MaturityLevel.SPOILED: [
                "出现掉粒、软烂或霉斑",
                "已变质，不建议食用",
                "葡萄容易发霉，购买时仔细检查"
            ],
        },
        'eat_days': {
            MaturityLevel.UNRIPE: 5,
            MaturityLevel.RIPE: 3,
            MaturityLevel.OVERRIPE: 2,
            MaturityLevel.SPOILED: 0,
        }
    },
}

DEFAULT_RULES = {
    'color_stages': {
        MaturityLevel.UNRIPE: {'green': (40, 100), 'pale': (0, 40)},
        MaturityLevel.RIPE: {'vibrant': (60, 100)},
        MaturityLevel.OVERRIPE: {'yellow': (30, 60), 'brown': (10, 30)},
        MaturityLevel.SPOILED: {'brown': (40, 100), 'dark': (30, 100)},
    },
    'spot_thresholds': {
        MaturityLevel.UNRIPE: (0, 5),
        MaturityLevel.RIPE: (5, 20),
        MaturityLevel.OVERRIPE: (20, 45),
        MaturityLevel.SPOILED: (45, 100),
    },
    'suggestions': {
        MaturityLevel.UNRIPE: [
            "根据颜色判断，成熟度可能较低",
            "建议放置观察或选择更成熟的",
        ],
        MaturityLevel.RIPE: [
            "外观状态良好，建议尽快享用",
            "可根据实际保存条件调整食用时间",
        ],
        MaturityLevel.OVERRIPE: [
            "外观显示成熟度较高",
            "建议尽快食用，避免进一步变质",
        ],
        MaturityLevel.SPOILED: [
            "外观显示可能已变质",
            "建议谨慎食用或丢弃",
        ],
    },
    'eat_days': {
        MaturityLevel.UNRIPE: 7,
        MaturityLevel.RIPE: 5,
        MaturityLevel.OVERRIPE: 2,
        MaturityLevel.SPOILED: 0,
    }
}


COLOR_RANGES = {
    'red': ((0, 0, 0), (50, 255, 255)),
    'dark_red': ((0, 0, 0), (30, 200, 200)),
    'green': ((35, 0, 0), (85, 255, 255)),
    'blue': ((100, 0, 0), (130, 255, 255)),
    'yellow': ((20, 0, 0), (35, 255, 255)),
    'orange': ((10, 0, 0), (25, 255, 255)),
    'purple': ((130, 0, 0), (170, 255, 255)),
    'dark_purple': ((140, 0, 0), (160, 200, 200)),
    'brown': ((0, 0, 0), (30, 100, 150)),
    'white': ((0, 0, 180), (180, 50, 255)),
    'pale': ((0, 0, 150), (180, 80, 255)),
    'vibrant': ((0, 80, 80), (180, 255, 255)),
    'dark_green': ((35, 50, 50), (85, 200, 200)),
    'dark': ((0, 0, 0), (180, 100, 100)),
    'mold': ((0, 0, 0), (180, 80, 120)),
}


class MaturityAnalyzer:
    def __init__(self):
        self.rules = FRUIT_MATURITY_RULES

    def analyze(self, image_path: str, fruit_name: str = None) -> MaturityResult:
        img = Image.open(image_path).convert('RGB')
        img_array = np.array(img)
        
        color_result = self._analyze_colors(img_array)
        texture_result = self._analyze_texture(img_array, fruit_name)
        
        rules = self._get_rules(fruit_name)
        maturity_level, confidence = self._determine_maturity(
            color_result, texture_result, rules
        )
        
        suggestions = rules['suggestions'].get(maturity_level, [])
        eat_days = rules['eat_days'].get(maturity_level, None)
        
        detailed_description = self._generate_description(
            fruit_name, maturity_level, color_result, texture_result
        )
        
        return MaturityResult(
            fruit_name=fruit_name or "未知水果",
            maturity_level=maturity_level,
            confidence=confidence,
            color_analysis=color_result,
            texture_analysis=texture_result,
            suggestions=suggestions,
            detailed_description=detailed_description,
            eat_within_days=eat_days
        )

    def _analyze_colors(self, img_array: np.ndarray) -> ColorAnalysisResult:
        hsv_image = self._rgb_to_hsv(img_array)
        
        color_ratios = {}
        for color_name, (hsv_low, hsv_high) in COLOR_RANGES.items():
            mask = self._create_color_mask(hsv_image, hsv_low, hsv_high)
            ratio = np.sum(mask) / (img_array.shape[0] * img_array.shape[1])
            color_ratios[color_name] = float(ratio * 100)
        
        dominant_colors = self._extract_dominant_colors(img_array)
        
        brightness = np.mean(hsv_image[:, :, 2]) / 255.0
        saturation = np.mean(hsv_image[:, :, 1]) / 255.0
        
        return ColorAnalysisResult(
            dominant_colors=dominant_colors,
            color_ratios=color_ratios,
            brightness=float(brightness),
            saturation=float(saturation)
        )

    def _analyze_texture(self, img_array: np.ndarray, fruit_name: str) -> TextureAnalysisResult:
        gray = np.mean(img_array, axis=2)
        
        contrast = self._calculate_contrast(gray)
        
        uniformity = self._calculate_uniformity(gray)
        
        roughness = self._calculate_roughness(gray)
        
        spot_ratio = self._calculate_spot_ratio(img_array, fruit_name)
        
        spot_description = self._describe_spot_ratio(spot_ratio, fruit_name)
        
        return TextureAnalysisResult(
            contrast=float(contrast),
            uniformity=float(uniformity),
            roughness=float(roughness),
            spot_ratio=float(spot_ratio),
            spot_description=spot_description
        )

    def _rgb_to_hsv(self, img_array: np.ndarray) -> np.ndarray:
        if HAS_OPENCV:
            return self._rgb_to_hsv_opencv(img_array)
        else:
            return self._rgb_to_hsv_numpy(img_array)

    def _rgb_to_hsv_opencv(self, img_array: np.ndarray) -> np.ndarray:
        if img_array.dtype != np.uint8:
            img_array = img_array.astype(np.uint8)
        
        hsv_image = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        return hsv_image.astype(np.float32)

    def _rgb_to_hsv_numpy(self, img_array: np.ndarray) -> np.ndarray:
        rgb = img_array.astype(np.float32) / 255.0
        
        r = rgb[:, :, 0]
        g = rgb[:, :, 1]
        b = rgb[:, :, 2]
        
        max_val = np.maximum(np.maximum(r, g), b)
        min_val = np.minimum(np.minimum(r, g), b)
        delta = max_val - min_val
        
        h = np.zeros_like(max_val)
        s = np.zeros_like(max_val)
        v = max_val
        
        nonzero_delta = delta > 1e-10
        
        s[nonzero_delta] = delta[nonzero_delta] / max_val[nonzero_delta]
        
        max_r = (r == max_val) & nonzero_delta
        max_g = (g == max_val) & nonzero_delta & ~max_r
        max_b = (b == max_val) & nonzero_delta & ~max_r & ~max_g
        
        h[max_r] = ((g[max_r] - b[max_r]) / delta[max_r]) % 6
        h[max_g] = ((b[max_g] - r[max_g]) / delta[max_g]) + 2
        h[max_b] = ((r[max_b] - g[max_b]) / delta[max_b]) + 4
        
        h = h * 60.0
        
        h[h < 0] += 360.0
        h = h / 2.0
        
        hsv_image = np.stack([
            h,
            s * 255.0,
            v * 255.0
        ], axis=-1)
        
        return hsv_image.astype(np.float32)

    def _create_color_mask(self, hsv_image: np.ndarray, 
                           low: Tuple[int, int, int], 
                           high: Tuple[int, int, int]) -> np.ndarray:
        lower = np.array(low, dtype=np.float32)
        upper = np.array(high, dtype=np.float32)
        
        mask = np.all((hsv_image >= lower) & (hsv_image <= upper), axis=2)
        return mask

    def _extract_dominant_colors(self, img_array: np.ndarray, 
                                   num_colors: int = 5) -> List[Tuple[Tuple[int, int, int], float]]:
        pixels = img_array.reshape(-1, 3)
        
        from sklearn.cluster import KMeans
        try:
            kmeans = KMeans(n_clusters=num_colors, random_state=42, n_init=10)
            kmeans.fit(pixels)
            
            colors = kmeans.cluster_centers_.astype(int)
            labels = kmeans.labels_
            
            counts = np.bincount(labels)
            total = len(labels)
            ratios = counts / total
            
            sorted_indices = np.argsort(ratios)[::-1]
            result = []
            for idx in sorted_indices:
                color = tuple(colors[idx])
                ratio = float(ratios[idx])
                result.append((color, ratio))
            
            return result
        except Exception:
            avg_color = tuple(np.mean(pixels, axis=0).astype(int))
            return [(avg_color, 1.0)]

    def _calculate_contrast(self, gray: np.ndarray) -> float:
        return np.std(gray)

    def _calculate_uniformity(self, gray: np.ndarray) -> float:
        mean = np.mean(gray)
        variance = np.var(gray)
        max_variance = (255.0 / 2) ** 2
        uniformity = 1.0 - (variance / max_variance) if max_variance > 0 else 1.0
        return max(0.0, min(1.0, uniformity))

    def _calculate_roughness(self, gray: np.ndarray) -> float:
        laplacian = np.gradient(np.gradient(gray, axis=0), axis=0) + \
                    np.gradient(np.gradient(gray, axis=1), axis=1)
        roughness = np.mean(np.abs(laplacian))
        return roughness

    def _calculate_spot_ratio(self, img_array: np.ndarray, fruit_name: str) -> float:
        hsv_image = self._rgb_to_hsv(img_array)
        
        brown_low = (0, 0, 0)
        brown_high = (30, 150, 180)
        brown_mask = self._create_color_mask(hsv_image, brown_low, brown_high)
        
        dark_low = (0, 0, 0)
        dark_high = (180, 100, 100)
        dark_mask = self._create_color_mask(hsv_image, dark_low, dark_high)
        
        combined_mask = brown_mask | dark_mask
        
        total_pixels = img_array.shape[0] * img_array.shape[1]
        spot_pixels = np.sum(combined_mask)
        
        ratio = (spot_pixels / total_pixels) * 100
        
        if fruit_name == '香蕉':
            yellow_low = (20, 50, 100)
            yellow_high = (35, 255, 255)
            yellow_mask = self._create_color_mask(hsv_image, yellow_low, yellow_high)
            yellow_ratio = np.sum(yellow_mask) / total_pixels
            
            if yellow_ratio > 0.3:
                ratio = ratio * 1.2
        
        return min(100.0, ratio)

    def _describe_spot_ratio(self, spot_ratio: float, fruit_name: str) -> str:
        if fruit_name == '香蕉':
            if spot_ratio < 5:
                return "表皮几乎无黑斑，非常新鲜"
            elif spot_ratio < 15:
                return f"表皮黑斑占比约 {spot_ratio:.1f}%，新鲜度良好"
            elif spot_ratio < 30:
                return f"表皮黑斑占比约 {spot_ratio:.1f}%，已成熟，建议尽快食用"
            elif spot_ratio < 50:
                return f"表皮黑斑占比约 {spot_ratio:.1f}%，成熟度较高，需尽快食用"
            else:
                return f"表皮黑斑占比约 {spot_ratio:.1f}%，可能已变质"
        else:
            if spot_ratio < 5:
                return "表皮无明显瑕疵，外观良好"
            elif spot_ratio < 15:
                return f"表皮瑕疵占比约 {spot_ratio:.1f}%，正常范围内"
            elif spot_ratio < 30:
                return f"表皮瑕疵占比约 {spot_ratio:.1f}%，需注意新鲜度"
            elif spot_ratio < 50:
                return f"表皮瑕疵占比约 {spot_ratio:.1f}%，新鲜度下降"
            else:
                return f"表皮瑕疵占比约 {spot_ratio:.1f}%，可能已变质"

    def _get_rules(self, fruit_name: str) -> Dict:
        if fruit_name in self.rules:
            return self.rules[fruit_name]
        
        for key in self.rules:
            if key in fruit_name or fruit_name in key:
                return self.rules[key]
        
        return DEFAULT_RULES

    def _determine_maturity(self, color_result: ColorAnalysisResult,
                            texture_result: TextureAnalysisResult,
                            rules: Dict) -> Tuple[MaturityLevel, float]:
        scores = {
            MaturityLevel.UNRIPE: 0.0,
            MaturityLevel.RIPE: 0.0,
            MaturityLevel.OVERRIPE: 0.0,
            MaturityLevel.SPOILED: 0.0,
        }
        
        color_stages = rules.get('color_stages', {})
        for level, color_ranges in color_stages.items():
            for color_name, (low, high) in color_ranges.items():
                actual = color_result.color_ratios.get(color_name, 0)
                if low <= actual <= high:
                    scores[level] += 1.0
                elif actual < low:
                    scores[level] += max(0, actual / low if low > 0 else 0)
                else:
                    scores[level] += max(0, (100 - actual) / (100 - high) if high < 100 else 0)
        
        spot_thresholds = rules.get('spot_thresholds', {})
        spot_ratio = texture_result.spot_ratio
        for level, (low, high) in spot_thresholds.items():
            if low <= spot_ratio <= high:
                scores[level] += 2.0
            elif spot_ratio < low:
                if level == MaturityLevel.UNRIPE or level == MaturityLevel.RIPE:
                    scores[level] += 1.5
            else:
                if level == MaturityLevel.OVERRIPE or level == MaturityLevel.SPOILED:
                    scores[level] += 1.5
        
        brightness = color_result.brightness
        saturation = color_result.saturation
        
        if brightness < 0.4:
            scores[MaturityLevel.OVERRIPE] += 0.5
            scores[MaturityLevel.SPOILED] += 1.0
        elif brightness > 0.7:
            scores[MaturityLevel.RIPE] += 0.5
        
        if saturation < 0.3:
            scores[MaturityLevel.OVERRIPE] += 0.5
            scores[MaturityLevel.SPOILED] += 0.5
        
        total_score = sum(scores.values())
        if total_score > 0:
            normalized_scores = {k: v / total_score for k, v in scores.items()}
        else:
            normalized_scores = {k: 0.25 for k in scores}
        
        best_level = max(normalized_scores.items(), key=lambda x: x[1])[0]
        confidence = normalized_scores[best_level]
        
        if spot_ratio > 50:
            best_level = MaturityLevel.SPOILED
            confidence = min(1.0, confidence + 0.2)
        
        return best_level, confidence

    def _generate_description(self, fruit_name: str,
                               maturity_level: MaturityLevel,
                               color_result: ColorAnalysisResult,
                               texture_result: TextureAnalysisResult) -> str:
        parts = []
        
        if fruit_name == '香蕉':
            parts.append(f"表皮黑斑占比 {texture_result.spot_ratio:.1f}%")
            if maturity_level == MaturityLevel.RIPE:
                days = 2
            elif maturity_level == MaturityLevel.OVERRIPE:
                days = 1
            elif maturity_level == MaturityLevel.UNRIPE:
                days = 5
            else:
                days = 0
            
            if days > 0:
                parts.append(f"建议 {days} 日内食用")
            else:
                parts.append("不建议食用")
        
        elif fruit_name in ['草莓', '葡萄']:
            if texture_result.spot_ratio < 10:
                parts.append("外观新鲜，无明显瑕疵")
            elif texture_result.spot_ratio < 25:
                parts.append(f"表皮瑕疵占比 {texture_result.spot_ratio:.1f}%")
            else:
                parts.append(f"表皮瑕疵较多，占比 {texture_result.spot_ratio:.1f}%")
        
        else:
            if texture_result.spot_ratio < 10:
                parts.append("表皮外观良好，无明显瑕疵")
            elif texture_result.spot_ratio < 25:
                parts.append(f"表皮有少量瑕疵，占比 {texture_result.spot_ratio:.1f}%")
            else:
                parts.append(f"表皮瑕疵较多，占比 {texture_result.spot_ratio:.1f}%")
            
            if color_result.brightness > 0.7:
                parts.append("色泽鲜亮")
            elif color_result.brightness > 0.4:
                parts.append("色泽正常")
            else:
                parts.append("色泽偏暗")
        
        return "，".join(parts)


def create_maturity_analyzer() -> MaturityAnalyzer:
    return MaturityAnalyzer()


__all__ = [
    'MaturityAnalyzer',
    'MaturityLevel',
    'MaturityResult',
    'ColorAnalysisResult',
    'TextureAnalysisResult',
    'create_maturity_analyzer',
    'FRUIT_MATURITY_RULES',
]
