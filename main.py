import sys
import os

from PyQt5.QtWidgets import QApplication, QMessageBox
from PyQt5.QtGui import QFont

from database import Database
from classifier import create_classifier
from main_window import MainWindow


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
    
    return missing_dependencies


def main():
    print("=" * 50)
    print("🍎 果蔬分类识别系统 启动中...")
    print("=" * 50)
    
    missing_deps = check_dependencies()
    if missing_deps:
        print(f"\n错误: 缺少以下依赖库: {', '.join(missing_deps)}")
        print("请运行以下命令安装依赖:")
        print("pip install -r requirements.txt")
        return
    
    try:
        print("\n正在初始化数据库...")
        database = Database()
        print("数据库初始化完成！")
    except Exception as e:
        print(f"数据库初始化失败: {e}")
        return
    
    try:
        print("\n正在加载图像识别模型...")
        print("首次运行需要下载预训练模型，请耐心等待...")
        classifier = create_classifier()
        print("图像识别模型加载完成！")
    except Exception as e:
        print(f"\n模型加载失败: {e}")
        print("\n可能的原因:")
        print("1. 网络连接问题 (需要下载预训练模型)")
        print("2. TensorFlow 版本不兼容")
        print("3. 内存不足")
        return
    
    try:
        print("\n正在启动图形界面...")
        app = QApplication(sys.argv)
        
        app.setStyle('Fusion')
        
        font = QFont("Microsoft YaHei", 9)
        app.setFont(font)
        
        window = MainWindow(classifier, database)
        window.show()
        
        print("系统启动成功！")
        print("=" * 50)
        
        sys.exit(app.exec_())
        
    except Exception as e:
        print(f"图形界面启动失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
