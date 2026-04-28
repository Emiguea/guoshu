import sys
import os
import argparse
from pathlib import Path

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
    TrainingConfig,
    FineTuningStage,
    LearningRateConfig,
    DataConfig,
    LossConfig,
    LabelSmoothingCrossEntropy,
    ContrastiveLoss,
    CombinedLoss,
    TripletLoss,
    SupConLoss,
    FruitDataLoader,
    ConfusingClassSampler,
    create_data_pipeline,
    FineTuningTrainer,
    create_fine_tuning_trainer,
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
    
    try:
        import cv2
    except ImportError:
        missing_dependencies.append("opencv-python")
    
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

训练模式说明:
  系统支持渐进式微调训练，包含三个阶段：
  
  阶段 1: frozen_backbone (冻结骨干网络)
    - 只训练新添加的分类头
    - 防止过拟合，快速学习新类别
    - 学习率: 1e-3
  
  阶段 2: partial_unfrozen (部分解冻)
    - 解冻顶层网络层继续微调
    - 学习率: 5e-4 (骨干网络学习率更低)
  
  阶段 3: fully_unfrozen (完全解冻)
    - 全网络微调
    - 学习率: 1e-4

损失函数配置:
  1. 标签平滑 (Label Smoothing)
     - 降低模型对训练集过度自信
     - 默认: smoothing=0.1
  
  2. 对比学习损失 (Contrastive Loss)
     - 对易混淆类别（苹果/梨、月季/玫瑰）
     - 单独采样对比学习损失，拉大特征间距
     - 默认: temperature=0.07, margin=0.5
  
  3. 有监督对比损失 (SupCon Loss)
     - 更高级的对比学习方法

学习率调度:
  - 余弦退火 (Cosine Annealing)
  - 学习率预热 (Warmup)
  - 可选: 周期余弦退火 (Cyclical Cosine Annealing)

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
    
    parser.add_argument(
        '--training-info',
        action='store_true',
        help='显示训练系统详细说明'
    )
    
    parser.add_argument(
        '--train',
        action='store_true',
        help='启用训练模式'
    )
    
    parser.add_argument(
        '--data-dir',
        type=str,
        default=None,
        help='训练数据目录路径 (ImageFolder 格式)'
    )
    
    parser.add_argument(
        '--num-classes',
        type=int,
        default=None,
        help='分类类别数量 (可选，不指定则自动从数据目录检测)'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='批量大小 (默认: 32)'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        nargs=3,
        default=[15, 20, 30],
        metavar=('FROZEN', 'PARTIAL', 'FULL'),
        help='三阶段训练轮数 (默认: 15 20 30)'
    )
    
    parser.add_argument(
        '--image-size',
        type=int,
        default=300,
        help='输入图像尺寸 (默认: 300)'
    )
    
    parser.add_argument(
        '--label-smoothing',
        type=float,
        default=0.1,
        help='标签平滑系数 (默认: 0.1, 0 表示禁用)'
    )
    
    parser.add_argument(
        '--no-contrastive',
        action='store_true',
        help='禁用对比学习损失'
    )
    
    parser.add_argument(
        '--contrastive-weight',
        type=float,
        default=0.3,
        help='对比学习损失权重 (默认: 0.3)'
    )
    
    parser.add_argument(
        '--supcon',
        action='store_true',
        help='启用有监督对比损失 (SupCon Loss)'
    )
    
    parser.add_argument(
        '--stages',
        type=str,
        nargs='+',
        choices=['frozen', 'partial', 'full'],
        default=['frozen', 'partial', 'full'],
        help='选择执行哪些训练阶段 (默认: 全部三个阶段)'
    )
    
    parser.add_argument(
        '--save-dir',
        type=str,
        default='./checkpoints',
        help='模型保存目录 (默认: ./checkpoints)'
    )
    
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='恢复训练的检查点路径'
    )
    
    return parser.parse_args()


def show_training_info():
    print("=" * 70)
    print("训练系统详细说明")
    print("=" * 70)
    print()
    print("【渐进式微调策略】")
    print()
    print("阶段 1: 冻结骨干网络 (Frozen Backbone)")
    print("  ├── 目的: 防止新初始化的分类头破坏预训练特征")
    print("  ├── 做法: 冻结骨干网络所有层，只训练分类头")
    print("  ├── 学习率: 1e-3 (相对较高，快速学习)")
    print("  ├── 轮数: 15 epochs (可配置)")
    print("  └── 效果: 快速适应新任务，过拟合风险低")
    print()
    print("阶段 2: 部分解冻 (Partial Unfrozen)")
    print("  ├── 目的: 让顶层网络适应新数据分布")
    print("  ├── 做法: 解冻骨干网络最后 20 层")
    print("  ├── 学习率: 5e-4 (分类头) vs 5e-5 (骨干网络)")
    print("  ├── 轮数: 20 epochs (可配置)")
    print("  └── 效果: 精细调整高层特征")
    print()
    print("阶段 3: 完全解冻 (Fully Unfrozen)")
    print("  ├── 目的: 全网络微调，进一步提升性能")
    print("  ├── 做法: 解冻所有网络层")
    print("  ├── 学习率: 1e-4 (整体较低，防止破坏预训练)")
    print("  ├── 轮数: 30 epochs (可配置)")
    print("  └── 效果: 全网络适应新数据，性能最佳")
    print()
    print("【学习率调度策略】")
    print()
    print("1. 学习率预热 (Warmup)")
    print("   ├── 前 3 epochs 学习率从低到高线性增加")
    print("   ├── 目的: 防止初期大学习率破坏预训练权重")
    print("   └── 配置: warmup_epochs=3, warmup_lr=1e-4")
    print()
    print("2. 余弦退火 (Cosine Annealing)")
    print("   ├── 学习率平滑下降，避免骤然下降")
    print("   ├── 公式: lr = min_lr + 0.5 × (initial_lr - min_lr) × (1 + cos(π × step/decay_steps))")
    print("   └── 配置: alpha=0.01 (最小学习率比例)")
    print()
    print("【损失函数设计】")
    print()
    print("1. 标签平滑 (Label Smoothing)")
    print("   ├── 问题: 模型过度自信，泛化能力差")
    print("   ├── 公式: y_smoothed = y_true × (1 - ε) + ε / K")
    print("   ├── 参数: ε=0.1 (平滑系数)")
    print("   └── 效果: 降低模型对训练标签的过度自信，提升泛化")
    print()
    print("2. 对比学习损失 (Contrastive Loss)")
    print("   ├── 问题: 易混淆类别特征间距小")
    print("   ├── 目标: 同类样本靠近，异类样本远离")
    print("   ├── 公式:")
    print("   │   L = y × d² + (1 - y) × max(margin - d, 0)²")
    print("   │   其中 d 是特征距离，margin=0.5")
    print("   ├── 易混淆类别 (单独采样加倍权重):")
    print("   │   - 苹果 ↔ 梨")
    print("   │   - 月季 ↔ 玫瑰")
    print("   │   - 西瓜 ↔ 哈密瓜")
    print("   │   - 香蕉 ↔ 芭蕉")
    print("   └── 效果: 拉大易混淆类别的特征间距")
    print()
    print("3. 有监督对比损失 (SupCon Loss)")
    print("   ├── 更先进的对比学习方法")
    print("   ├── 利用标签信息指导对比学习")
    print("   ├── 公式: L = -Σ log(exp(sim_i/τ) / Σ exp(sim_j/τ))")
    print("   └── 配置: supcon_temperature=0.1")
    print()
    print("【数据增强策略】")
    print()
    print("训练时应用:")
    print("  • 随机旋转: ±20°")
    print("  • 随机缩放: ±20%")
    print("  • 随机水平翻转")
    print("  • 随机平移: ±10%")
    print("  • 颜色抖动: 亮度、对比度、色相、饱和度")
    print()
    print("【使用示例】")
    print()
    print("1. 完整三阶段训练 (自动检测类别数):")
    print("   python main.py --train --data-dir ./fruit_dataset")
    print()
    print("2. 只训练特定阶段:")
    print("   python main.py --train --data-dir ./data --stages frozen partial")
    print()
    print("3. 自定义训练参数:")
    print("   python main.py --train --data-dir ./data")
    print("     --batch-size 16 --epochs 10 15 20 --image-size 380")
    print()
    print("4. 禁用对比学习，只使用标签平滑:")
    print("   python main.py --train --data-dir ./data --no-contrastive")
    print("     --label-smoothing 0.1")
    print()
    print("5. 启用有监督对比损失:")
    print("   python main.py --train --data-dir ./data --supcon")
    print()
    print("6. 手动指定类别数 (用于校验):")
    print("   python main.py --train --data-dir ./fruit_dataset --num-classes 50")
    print("   注意: 如果检测到的类别数与指定不一致，会显示警告")
    print()
    print("=" * 70)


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


def run_training(args):
    print("\n" + "#" * 70)
    print("训练模式启动")
    print("#" * 70)
    
    if not args.data_dir:
        print("\n错误: 训练模式需要指定数据目录 (--data-dir)")
        print("使用示例: python main.py --train --data-dir ./fruit_dataset")
        return
    
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"\n错误: 数据目录不存在: {data_dir}")
        return
    
    print(f"\n数据目录: {data_dir}")
    print(f"批量大小: {args.batch_size}")
    print(f"图像尺寸: {args.image_size} x {args.image_size}")
    print(f"训练轮数: 冻结={args.epochs[0]}, 部分解冻={args.epochs[1]}, 完全解冻={args.epochs[2]}")
    print(f"标签平滑: {args.label_smoothing}" + (" (禁用)" if args.label_smoothing == 0 else ""))
    print(f"对比学习: {'禁用' if args.no_contrastive else '启用 (权重=' + str(args.contrastive_weight) + ')'}")
    print(f"有监督对比损失: {'启用' if args.supcon else '禁用'}")
    print(f"执行阶段: {args.stages}")
    if args.num_classes is not None:
        print(f"用户指定类别数: {args.num_classes}")
    
    print("\n" + "-" * 70)
    print("正在加载数据...")
    print("-" * 70)
    
    try:
        data_loader = FruitDataLoader(
            data_dir=str(data_dir),
            config=DataConfig(
                image_size=(args.image_size, args.image_size),
                batch_size=args.batch_size,
                val_split=0.2,
                test_split=0.1,
                use_data_augmentation=True,
            ),
        )
        
        class_names = data_loader.class_names
        num_classes = len(class_names)
        class_counts = data_loader.class_counts
        
        print(f"\n数据加载完成!")
        print(f"  检测到的类别数: {num_classes}")
        print(f"  类别列表: {class_names[:10]}{'...' if len(class_names) > 10 else ''}")
        
        sample_counts = data_loader.get_sample_counts()
        print(f"  训练样本数: {sample_counts.get('train', '未知')}")
        print(f"  验证样本数: {sample_counts.get('val', '未知')}")
        print(f"  测试样本数: {sample_counts.get('test', '未知')}")
        
        if args.num_classes is not None:
            if args.num_classes != num_classes:
                print(f"\n⚠️  警告: 用户指定的类别数 ({args.num_classes}) 与实际检测到的类别数 ({num_classes}) 不一致!")
                print(f"   将使用实际检测到的类别数: {num_classes}")
        
    except Exception as e:
        print(f"\n数据加载失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "-" * 70)
    print("正在创建训练器...")
    print("-" * 70)
    
    try:
        model_name_map = {
            'mobilenet_v2': 'mobilenet_v2',
            'efficientnet_b3': 'efficientnet_b3',
            'efficientnet_b4': 'efficientnet_b4',
            'efficientnet_b5': 'efficientnet_b5',
        }
        
        base_model_name = model_name_map.get(args.model, 'efficientnet_b3')
        
        trainer = create_fine_tuning_trainer(
            num_classes=num_classes,
            base_model_name=base_model_name,
            image_size=(args.image_size, args.image_size),
            train_dataset=data_loader.get_train_dataset(),
            val_dataset=data_loader.get_val_dataset(),
            test_dataset=data_loader.get_test_dataset(),
            class_names=class_names,
            class_weights=data_loader.get_class_weights(),
            use_label_smoothing=args.label_smoothing > 0,
            label_smoothing=args.label_smoothing,
            use_contrastive_loss=not args.no_contrastive,
            contrastive_weight=args.contrastive_weight,
            epochs_frozen=args.epochs[0],
            epochs_partial=args.epochs[1],
            epochs_full=args.epochs[2],
        )
        
        if args.checkpoint and Path(args.checkpoint).exists():
            print(f"\n正在从检查点恢复: {args.checkpoint}")
            trainer.load_model(args.checkpoint)
        
    except Exception as e:
        print(f"\n训练器创建失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "#" * 70)
    print("开始训练")
    print("#" * 70)
    
    try:
        stage_map = {
            'frozen': FineTuningStage.FROZEN_BACKBONE,
            'partial': FineTuningStage.PARTIAL_UNFROZEN,
            'full': FineTuningStage.FULLY_UNFROZEN,
        }
        
        all_history = {}
        
        for stage_name in args.stages:
            stage = stage_map[stage_name]
            
            print(f"\n{'='*70}")
            print(f"阶段: {stage.value}")
            print(f"{'='*70}")
            
            history = trainer.train_stage(stage=stage)
            all_history[stage.value] = history
        
        print("\n" + "#" * 70)
        print("训练完成!")
        print("#" * 70)
        
        if data_loader.get_test_dataset() is not None:
            print("\n" + "-" * 70)
            print("正在测试集上评估...")
            print("-" * 70)
            results = trainer.evaluate()
            print(f"\n测试集结果:")
            for metric_name, metric_value in results.items():
                print(f"  {metric_name}: {metric_value:.4f}")
        
        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = os.path.join(save_dir, f"final_model_{args.model}.keras")
        trainer.save_model(timestamp)
        
        print(f"\n模型已保存到: {timestamp}")
        
    except Exception as e:
        print(f"\n训练失败: {e}")
        import traceback
        traceback.print_exc()
        return


def run_gui(args):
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
        print("  │  FineTuningTrainer: models/training/    │")
        print("  │  (训练系统，渐进式微调)                   │")
        print("  └─────────────────────────────────────────┘")
        print("=" * 60)
        print("\n提示:")
        print("  • 查看可用模型: python main.py --list-models")
        print("  • 查看支持果蔬: python main.py --list-fruits")
        print("  • 查看 Focal Loss 信息: python main.py --focal-loss-info")
        print("  • 查看训练系统说明: python main.py --training-info")
        print("  • 切换模型: python main.py -m <模型ID>")
        print("  • 训练模式: python main.py --train --data-dir <数据目录>")
        print("=" * 60)
        
        sys.exit(app.exec_())
        
    except Exception as e:
        print(f"图形界面启动失败: {e}")
        import traceback
        traceback.print_exc()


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
    
    if args.training_info:
        show_training_info()
        return
    
    if args.train:
        run_training(args)
    else:
        run_gui(args)


if __name__ == "__main__":
    main()
