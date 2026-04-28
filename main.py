import sys
import os
import argparse

from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QFont

from models import (
    DataModel, 
    ClassifierModel, 
    ModelType,
    get_model_info,
    FocalLoss,
    BinaryFocalLoss,
    CategoricalFocalLoss,
    get_focal_loss,
    MaturityAnalyzer,
    FRUIT_MATURITY_RULES,
)
from controllers import MainController
from views import MainWindow


DEFAULT_MODEL = ModelType.EFFICIENTNET_B4


def check_dependencies():
    missing_dependencies = []
    
    try:
        import PyQt5
    except ImportError:
        missing_dependencies.append("PyQt5")
    
    try:
        import tensorflow
    except ImportError:
        missing_dependencies.append("tensorflow")
    
    try:
        from PIL import Image
    except ImportError:
        missing_dependencies.append("Pillow")
    
    try:
        import numpy
    except ImportError:
        missing_dependencies.append("numpy")
    
    try:
        import sklearn
    except ImportError:
        missing_dependencies.append("scikit-learn")
    
    return missing_dependencies


def parse_args():
    parser = argparse.ArgumentParser(
        description='果蔬分类识别系统 - 基于深度学习的图像分类识别系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
可用模型:
  mobilenet_v2    - 轻量级模型，速度快，输入尺寸 224x224
  efficientnet_b3 - 平衡速度和精度，输入尺寸 300x300
  efficientnet_b4 - 高精度模型 (默认)，输入尺寸 380x380
  efficientnet_b5 - 最高精度模型，输入尺寸 456x456

关于成熟度检测:
  系统支持对识别出的果蔬进行成熟度与新鲜度分析，包括：
  - 表皮色泽分布分析（颜色比例、亮度、饱和度）
  - 质地纹理分析（对比度、均匀度、粗糙度）
  - 黑斑/瑕疵占比计算
  - 四级成熟度判断：未熟/可食/过熟/变质
  - 个性化食用建议和保存期限提示

支持的果蔬（带专用成熟度规则）:
  香蕉、苹果、橙子、草莓、西瓜、葡萄
  （其他果蔬使用通用规则）

关于 Focal Loss:
  Focal Loss 主要用于训练阶段，解决类别不平衡问题。
  对于使用 ImageNet 预训练权重的模型，推理阶段不涉及损失函数。
  如需使用 Focal Loss 微调模型，请参考 models/losses.py 中的实现。
        '''
    )
    
    parser.add_argument(
        '-m', '--model',
        type=str,
        default='efficientnet_b4',
        choices=['mobilenet_v2', 'efficientnet_b3', 'efficientnet_b4', 'efficientnet_b5'],
        help='选择使用的模型 (默认: efficientnet_b4)'
    )
    
    parser.add_argument(
        '--list-models',
        action='store_true',
        help='列出所有可用的模型'
    )
    
    parser.add_argument(
        '--list-fruits',
        action='store_true',
        help='列出支持专用成熟度规则的果蔬'
    )
    
    parser.add_argument(
        '--focal-loss-info',
        action='store_true',
        help='显示 Focal Loss 相关信息'
    )
    
    return parser.parse_args()


def show_focal_loss_info():
    print("=" * 60)
    print("Focal Loss 说明")
    print("=" * 60)
    print()
    print("【什么是 Focal Loss？】")
    print("Focal Loss 是一种用于解决类别不平衡问题的损失函数，")
    print("通过降低易分样本的权重，让模型更关注难分样本。")
    print()
    print("【公式】")
    print("  FL = -α_t × (1 - p_t)^γ × log(p_t)")
    print()
    print("【参数说明】")
    print("  • α (alpha): 平衡因子，用于平衡正负样本的权重")
    print("    - 通常设置为 0.25（正样本）或根据类别频率计算")
    print()
    print("  • γ (gamma): 聚焦参数，控制降低易分样本权重的程度")
    print("    - γ=0: 等同于标准 Cross Entropy Loss")
    print("    - γ=2: 论文推荐值，效果较好")
    print("    - γ越大：对易分样本的抑制越强")
    print()
    print("【与 Cross Entropy 的对比】")
    print("  Cross Entropy: 所有样本权重相同")
    print("  Focal Loss: 易分样本权重降低，难分样本权重保持")
    print()
    print("【适用场景】")
    print("  ✓ 类别不平衡的数据集")
    print("  ✓ 存在大量易分样本的情况")
    print("  ✓ 需要模型关注难分样本的任务")
    print()
    print("【本系统中的使用】")
    print("  注意：本系统使用的是 ImageNet 预训练模型，")
    print("  这些模型已经用 Cross Entropy Loss 训练完成。")
    print()
    print("  Focal Loss 主要用于：")
    print("  1. 微调（Fine-tuning）预训练模型时")
    print("  2. 训练自定义数据集时")
    print()
    print("  提供的 Focal Loss 类位于: models/losses.py")
    print("  包含: FocalLoss, BinaryFocalLoss, CategoricalFocalLoss")
    print("=" * 60)


def show_available_models():
    models = get_model_info()
    print("=" * 60)
    print("可用模型列表")
    print("=" * 60)
    print()
    
    for model_id, info in models.items():
        print(f"【{info['name']}】")
        print(f"  ID: {model_id}")
        print(f"  输入尺寸: {info['input_size'][0]} x {info['input_size'][1]}")
        print(f"  描述: {info['description']}")
        print()
    
    print("=" * 60)
    print("使用示例:")
    print("  python main.py -m efficientnet_b4")
    print("  python main.py --model mobilenet_v2")
    print("=" * 60)


def show_supported_fruits():
    print("=" * 60)
    print("支持专用成熟度规则的果蔬")
    print("=" * 60)
    print()
    print("【支持专用规则的果蔬】")
    for fruit in FRUIT_MATURITY_RULES.keys():
        print(f"  ✓ {fruit}")
    print()
    print("【成熟度等级】")
    print("  🌱 未熟 - 尚未成熟，建议放置等待")
    print("  ✅ 可食 - 最佳食用时期")
    print("  ⚠️ 过熟 - 已过最佳时期，建议尽快食用")
    print("  🚫 变质 - 已变质，不建议食用")
    print()
    print("【分析维度】")
    print("  • 表皮色泽分布分析")
    print("  • 质地纹理分析")
    print("  • 黑斑/瑕疵占比计算")
    print("  • 个性化食用建议")
    print("  • 保存期限提示")
    print()
    print("【说明】")
    print("  其他果蔬将使用通用成熟度规则进行分析，")
    print("  分析结果仅供参考。")
    print("=" * 60)


def get_model_type_from_arg(model_arg: str) -> ModelType:
    model_map = {
        'mobilenet_v2': ModelType.MOBILENET_V2,
        'efficientnet_b3': ModelType.EFFICIENTNET_B3,
        'efficientnet_b4': ModelType.EFFICIENTNET_B4,
        'efficientnet_b5': ModelType.EFFICIENTNET_B5,
    }
    return model_map.get(model_arg, DEFAULT_MODEL)


def main():
    args = parse_args()
    
    if args.list_models:
        show_available_models()
        return
    
    if args.list_fruits:
        show_supported_fruits()
        return
    
    if args.focal_loss_info:
        show_focal_loss_info()
        return
    
    print("=" * 60)
    print("🍎 果蔬分类识别系统 启动中...")
    print("=" * 60)
    
    missing_deps = check_dependencies()
    if missing_deps:
        print(f"\n错误: 缺少以下依赖库: {', '.join(missing_deps)}")
        print("请运行以下命令安装依赖:")
        print("pip install -r requirements.txt")
        return
    
    model_type = get_model_type_from_arg(args.model)
    print(f"\n已选择模型: {model_type.value}")
    
    try:
        print("\n正在初始化数据模型 (DataModel)...")
        data_model = DataModel()
        print("数据模型初始化完成！")
    except Exception as e:
        print(f"数据模型初始化失败: {e}")
        return
    
    try:
        print("\n正在初始化分类器模型 (ClassifierModel)...")
        classifier_model = ClassifierModel(model_type=model_type)
        print("分类器模型初始化完成！")
    except Exception as e:
        print(f"分类器模型初始化失败: {e}")
        return
    
    try:
        print("\n正在初始化成熟度分析器 (MaturityAnalyzer)...")
        maturity_analyzer = MaturityAnalyzer()
        print(f"成熟度分析器初始化完成！支持 {len(FRUIT_MATURITY_RULES)} 种果蔬的专用规则")
    except Exception as e:
        print(f"成熟度分析器初始化失败: {e}")
        return
    
    try:
        print("\n正在加载预训练模型...")
        print("首次运行需要下载模型权重，请耐心等待...")
        classifier_model.load_model()
        print("预训练模型加载完成！")
    except Exception as e:
        print(f"\n模型加载失败: {e}")
        print("\n可能的原因:")
        print("1. 网络连接问题 (需要下载预训练模型)")
        print("2. TensorFlow 版本不兼容")
        print("3. 内存不足")
        print(f"4. 模型文件较大 (EfficientNet-B4 约 75MB)")
        return
    
    try:
        print("\n正在创建控制器 (MainController)...")
        controller = MainController(data_model, classifier_model, maturity_analyzer)
        print("控制器创建完成！")
    except Exception as e:
        print(f"控制器创建失败: {e}")
        return
    
    try:
        print("\n正在启动图形界面...")
        app = QApplication(sys.argv)
        
        app.setStyle('Fusion')
        
        font = QFont("Microsoft YaHei", 9)
        app.setFont(font)
        
        window = MainWindow()
        window.set_controller(controller)
        window.show()
        
        model_info = controller.get_current_model_info()
        print("\n" + "=" * 60)
        print("系统启动成功！")
        print("=" * 60)
        print(f"\n当前模型信息:")
        print(f"  模型名称: {model_info['name']}")
        print(f"  输入尺寸: {model_info['input_size'][0]} x {model_info['input_size'][1]}")
        print(f"  模型描述: {model_info['description']}")
        print(f"\n成熟度检测: 已启用")
        print(f"  支持专用规则的果蔬: {', '.join(FRUIT_MATURITY_RULES.keys())}")
        print("\nMVC 架构说明:")
        print("  ┌─────────────────────────────────────────┐")
        print("  │              View (视图)                │")
        print("  │         views/main_window.py            │")
        print("  │         (仅负责 UI 渲染和事件)           │")
        print("  └───────────────┬─────────────────────────┘")
        print("                  │ 调用")
        print("                  ▼")
        print("  ┌─────────────────────────────────────────┐")
        print("  │          Controller (控制器)            │")
        print("  │      controllers/main_controller.py     │")
        print("  │      (协调业务逻辑，连接 View 和 Model)   │")
        print("  └───────────────┬─────────────────────────┘")
        print("                  │ 调用")
        print("                  ▼")
        print("  ┌─────────────────────────────────────────┐")
        print("  │            Model (模型)                  │")
        print("  │  DataModel: models/data_model.py        │")
        print("  │  ClassifierModel: models/classifier_    │")
        print("  │  model.py (图像分类)                      │")
        print("  │  MaturityAnalyzer: models/maturity_     │")
        print("  │  analyzer.py (成熟度与新鲜度分析)         │")
        print("  │  FocalLoss: models/losses.py            │")
        print("  │  (损失函数，用于训练/微调)                │")
        print("  └─────────────────────────────────────────┘")
        print("=" * 60)
        print("\n提示:")
        print("  • 查看可用模型: python main.py --list-models")
        print("  • 查看支持果蔬: python main.py --list-fruits")
        print("  • 查看 Focal Loss 信息: python main.py --focal-loss-info")
        print("  • 切换模型: python main.py -m <模型ID>")
        print("=" * 60)
        
        sys.exit(app.exec_())
        
    except Exception as e:
        print(f"图形界面启动失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
