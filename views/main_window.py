import sys
import os
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QTableWidget, QTableWidgetItem,
    QTabWidget, QGroupBox, QMessageBox, QSplitter, QFrame,
    QLineEdit, QDateEdit, QHeaderView, QProgressBar, QSpinBox,
    QScrollArea, QTextEdit
)
from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QPixmap, QImage, QFont, QColor
from typing import List, Dict, Optional, Callable

from models import MaturityResult, MaturityLevel


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.controller = None
        
        self.setWindowTitle("果蔬分类识别系统")
        self.setGeometry(100, 100, 1400, 900)
        self.setMinimumSize(1200, 800)
        
        self.init_ui()

    def set_controller(self, controller) -> None:
        self.controller = controller
        self.controller.set_callbacks(
            on_start=self._on_recognition_start,
            on_complete=self._on_recognition_complete,
            on_error=self._on_recognition_error,
            on_maturity_complete=self._on_maturity_complete
        )
        self.load_history()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        header = self.create_header()
        main_layout.addWidget(header)
        
        tabs = QTabWidget()
        tabs.setStyleSheet("""
            QTabWidget::pane {
                border: 1px solid #d0d0d0;
                border-radius: 4px;
                margin-top: -1px;
            }
            QTabBar::tab {
                background: #f0f0f0;
                border: 1px solid #d0d0d0;
                border-bottom: none;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                padding: 8px 20px;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background: white;
                border-bottom: 1px solid white;
            }
            QTabBar::tab:hover {
                background: #e8e8e8;
            }
        """)
        
        recognition_tab = self.create_recognition_tab()
        history_tab = self.create_history_tab()
        
        tabs.addTab(recognition_tab, "图像识别")
        tabs.addTab(history_tab, "历史记录")
        
        main_layout.addWidget(tabs)

    def create_header(self):
        header_frame = QFrame()
        header_frame.setStyleSheet("""
            QFrame {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                border-radius: 8px;
            }
        """)
        header_layout = QHBoxLayout(header_frame)
        
        title_label = QLabel("🍎 果蔬分类识别系统")
        title_label.setFont(QFont("Microsoft YaHei", 18, QFont.Bold))
        title_label.setStyleSheet("color: white;")
        
        subtitle_label = QLabel("基于深度学习的图像分类识别系统 | 成熟度检测")
        subtitle_label.setFont(QFont("Microsoft YaHei", 10))
        subtitle_label.setStyleSheet("color: rgba(255, 255, 255, 0.8);")
        
        header_layout.addWidget(title_label)
        header_layout.addStretch()
        header_layout.addWidget(subtitle_label)
        
        return header_frame

    def create_recognition_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        main_splitter = QSplitter(Qt.Horizontal)
        
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        
        image_group = QGroupBox("图像预览")
        image_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 14px;
                border: 2px solid #e0e0e0;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
        """)
        image_layout = QVBoxLayout(image_group)
        
        self.image_label = QLabel()
        self.image_label.setMinimumSize(400, 400)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("""
            QLabel {
                border: 2px dashed #999;
                border-radius: 4px;
                background-color: #fafafa;
            }
        """)
        self.image_label.setText("请导入图片")
        self.image_label.setFont(QFont("Microsoft YaHei", 12))
        
        button_layout = QHBoxLayout()
        
        self.import_btn = QPushButton("📁 导入图片")
        self.import_btn.setMinimumHeight(40)
        self.import_btn.setStyleSheet("""
            QPushButton {
                background-color: #667eea;
                color: white;
                border: none;
                border-radius: 6px;
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #5a6fd6;
            }
            QPushButton:pressed {
                background-color: #4a5fc6;
            }
        """)
        self.import_btn.clicked.connect(self.import_image)
        
        self.recognize_btn = QPushButton("🔍 开始识别")
        self.recognize_btn.setMinimumHeight(40)
        self.recognize_btn.setEnabled(False)
        self.recognize_btn.setStyleSheet("""
            QPushButton {
                background-color: #10b981;
                color: white;
                border: none;
                border-radius: 6px;
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #059669;
            }
            QPushButton:pressed {
                background-color: #047857;
            }
            QPushButton:disabled {
                background-color: #9ca3af;
            }
        """)
        self.recognize_btn.clicked.connect(self.recognize_image)
        
        button_layout.addWidget(self.import_btn)
        button_layout.addWidget(self.recognize_btn)
        
        image_layout.addWidget(self.image_label)
        image_layout.addLayout(button_layout)
        
        left_layout.addWidget(image_group)
        
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        
        right_splitter = QSplitter(Qt.Vertical)
        
        results_group = QGroupBox("识别结果")
        results_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 14px;
                border: 2px solid #e0e0e0;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
        """)
        results_layout = QVBoxLayout(results_group)
        
        topk_layout = QHBoxLayout()
        topk_label = QLabel("显示前 N 个结果:")
        topk_label.setStyleSheet("font-weight: normal; font-size: 12px;")
        self.topk_spinbox = QSpinBox()
        self.topk_spinbox.setRange(1, 10)
        self.topk_spinbox.setValue(5)
        self.topk_spinbox.setStyleSheet("font-weight: normal;")
        topk_layout.addWidget(topk_label)
        topk_layout.addWidget(self.topk_spinbox)
        topk_layout.addStretch()
        
        results_layout.addLayout(topk_layout)
        
        self.results_table = QTableWidget()
        self.results_table.setColumnCount(3)
        self.results_table.setHorizontalHeaderLabels(["排名", "分类结果", "置信度"])
        self.results_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.results_table.setMinimumHeight(150)
        self.results_table.setStyleSheet("""
            QTableWidget {
                border: 1px solid #e0e0e0;
                border-radius: 4px;
                gridline-color: #f0f0f0;
            }
            QTableWidget::item {
                padding: 8px;
            }
            QHeaderView::section {
                background-color: #f8f9fa;
                padding: 8px;
                border: none;
                border-bottom: 2px solid #667eea;
                font-weight: bold;
            }
        """)
        self.results_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.results_table.setSelectionBehavior(QTableWidget.SelectRows)
        
        results_layout.addWidget(self.results_table)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #e0e0e0;
                border-radius: 4px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #667eea;
                border-radius: 3px;
            }
        """)
        results_layout.addWidget(self.progress_bar)
        
        self.status_label = QLabel("就绪")
        self.status_label.setStyleSheet("color: #666; font-size: 12px;")
        results_layout.addWidget(self.status_label)
        
        right_splitter.addWidget(results_group)
        
        maturity_group = QGroupBox("🍎 成熟度与新鲜度分析")
        maturity_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 14px;
                border: 2px solid #e0e0e0;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
        """)
        maturity_layout = QVBoxLayout(maturity_group)
        
        maturity_header_layout = QHBoxLayout()
        
        self.maturity_status_label = QLabel("成熟度状态: 待分析")
        self.maturity_status_label.setFont(QFont("Microsoft YaHei", 14, QFont.Bold))
        self.maturity_status_label.setStyleSheet("color: #666;")
        
        self.maturity_confidence_label = QLabel("置信度: -")
        self.maturity_confidence_label.setStyleSheet("color: #888; font-size: 12px;")
        
        maturity_header_layout.addWidget(self.maturity_status_label)
        maturity_header_layout.addStretch()
        maturity_header_layout.addWidget(self.maturity_confidence_label)
        
        maturity_layout.addLayout(maturity_header_layout)
        
        details_group = QGroupBox("分析详情")
        details_group.setStyleSheet("""
            QGroupBox {
                font-weight: normal;
                font-size: 12px;
                border: 1px solid #d0d0d0;
                border-radius: 4px;
                margin-top: 5px;
                padding-top: 5px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 3px 0 3px;
            }
        """)
        details_layout = QVBoxLayout(details_group)
        
        self.maturity_details_text = QTextEdit()
        self.maturity_details_text.setReadOnly(True)
        self.maturity_details_text.setMinimumHeight(100)
        self.maturity_details_text.setStyleSheet("""
            QTextEdit {
                border: none;
                background-color: #fafafa;
                font-size: 13px;
                line-height: 1.6;
            }
        """)
        self.maturity_details_text.setPlaceholderText("识别后将显示成熟度分析详情...")
        
        details_layout.addWidget(self.maturity_details_text)
        maturity_layout.addWidget(details_group)
        
        suggestions_group = QGroupBox("💡 建议与提示")
        suggestions_group.setStyleSheet("""
            QGroupBox {
                font-weight: normal;
                font-size: 12px;
                border: 1px solid #d0d0d0;
                border-radius: 4px;
                margin-top: 5px;
                padding-top: 5px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 3px 0 3px;
            }
        """)
        suggestions_layout = QVBoxLayout(suggestions_group)
        
        self.suggestions_text = QTextEdit()
        self.suggestions_text.setReadOnly(True)
        self.suggestions_text.setMinimumHeight(80)
        self.suggestions_text.setStyleSheet("""
            QTextEdit {
                border: none;
                background-color: #f0f9ff;
                font-size: 13px;
                line-height: 1.6;
            }
        """)
        self.suggestions_text.setPlaceholderText("识别后将显示食用建议...")
        
        suggestions_layout.addWidget(self.suggestions_text)
        maturity_layout.addWidget(suggestions_group)
        
        self.eat_within_label = QLabel("")
        self.eat_within_label.setAlignment(Qt.AlignCenter)
        self.eat_within_label.setStyleSheet("""
            QLabel {
                background-color: #fff3cd;
                border: 1px solid #ffecb5;
                border-radius: 4px;
                padding: 10px;
                font-weight: bold;
                font-size: 14px;
                color: #856404;
            }
        """)
        self.eat_within_label.setVisible(False)
        
        maturity_layout.addWidget(self.eat_within_label)
        
        right_splitter.addWidget(maturity_group)
        
        right_splitter.setSizes([200, 400])
        
        right_layout.addWidget(right_splitter)
        
        main_splitter.addWidget(left_widget)
        main_splitter.addWidget(right_widget)
        main_splitter.setSizes([500, 700])
        
        layout.addWidget(main_splitter)
        
        return widget

    def create_history_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        search_group = QGroupBox("搜索筛选")
        search_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 14px;
                border: 2px solid #e0e0e0;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
        """)
        search_layout = QHBoxLayout(search_group)
        
        keyword_label = QLabel("关键词:")
        keyword_label.setStyleSheet("font-weight: normal; font-size: 12px;")
        self.keyword_input = QLineEdit()
        self.keyword_input.setPlaceholderText("输入分类名称或图片路径...")
        self.keyword_input.setStyleSheet("""
            QLineEdit {
                padding: 8px;
                border: 1px solid #d0d0d0;
                border-radius: 4px;
            }
            QLineEdit:focus {
                border-color: #667eea;
            }
        """)
        
        date_label = QLabel("日期范围:")
        date_label.setStyleSheet("font-weight: normal; font-size: 12px;")
        self.start_date = QDateEdit()
        self.start_date.setCalendarPopup(True)
        self.start_date.setDisplayFormat("yyyy-MM-dd")
        self.start_date.setStyleSheet("""
            QDateEdit {
                padding: 6px;
                border: 1px solid #d0d0d0;
                border-radius: 4px;
            }
        """)
        
        to_label = QLabel("至")
        to_label.setStyleSheet("font-weight: normal;")
        
        self.end_date = QDateEdit()
        self.end_date.setCalendarPopup(True)
        self.end_date.setDisplayFormat("yyyy-MM-dd")
        self.end_date.setStyleSheet("""
            QDateEdit {
                padding: 6px;
                border: 1px solid #d0d0d0;
                border-radius: 4px;
            }
        """)
        
        self.search_btn = QPushButton("🔍 搜索")
        self.search_btn.setMinimumHeight(35)
        self.search_btn.setStyleSheet("""
            QPushButton {
                background-color: #667eea;
                color: white;
                border: none;
                border-radius: 4px;
                font-weight: bold;
                padding: 0 20px;
            }
            QPushButton:hover {
                background-color: #5a6fd6;
            }
        """)
        self.search_btn.clicked.connect(self.search_history)
        
        self.refresh_btn = QPushButton("🔄 刷新")
        self.refresh_btn.setMinimumHeight(35)
        self.refresh_btn.setStyleSheet("""
            QPushButton {
                background-color: #f59e0b;
                color: white;
                border: none;
                border-radius: 4px;
                font-weight: bold;
                padding: 0 20px;
            }
            QPushButton:hover {
                background-color: #d97706;
            }
        """)
        self.refresh_btn.clicked.connect(self.load_history)
        
        self.delete_btn = QPushButton("🗑️ 删除选中")
        self.delete_btn.setMinimumHeight(35)
        self.delete_btn.setStyleSheet("""
            QPushButton {
                background-color: #ef4444;
                color: white;
                border: none;
                border-radius: 4px;
                font-weight: bold;
                padding: 0 20px;
            }
            QPushButton:hover {
                background-color: #dc2626;
            }
        """)
        self.delete_btn.clicked.connect(self.delete_selected_records)
        
        self.clear_btn = QPushButton("🧹 清空所有")
        self.clear_btn.setMinimumHeight(35)
        self.clear_btn.setStyleSheet("""
            QPushButton {
                background-color: #6b7280;
                color: white;
                border: none;
                border-radius: 4px;
                font-weight: bold;
                padding: 0 20px;
            }
            QPushButton:hover {
                background-color: #4b5563;
            }
        """)
        self.clear_btn.clicked.connect(self.clear_all_records)
        
        search_layout.addWidget(keyword_label)
        search_layout.addWidget(self.keyword_input)
        search_layout.addWidget(date_label)
        search_layout.addWidget(self.start_date)
        search_layout.addWidget(to_label)
        search_layout.addWidget(self.end_date)
        search_layout.addWidget(self.search_btn)
        search_layout.addWidget(self.refresh_btn)
        search_layout.addWidget(self.delete_btn)
        search_layout.addWidget(self.clear_btn)
        
        layout.addWidget(search_group)
        
        self.history_table = QTableWidget()
        self.history_table.setColumnCount(6)
        self.history_table.setHorizontalHeaderLabels(
            ["ID", "图片路径", "分类结果", "置信度", "识别时间", "操作"]
        )
        self.history_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self.history_table.setColumnWidth(0, 60)
        self.history_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.history_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Fixed)
        self.history_table.setColumnWidth(2, 150)
        self.history_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Fixed)
        self.history_table.setColumnWidth(3, 100)
        self.history_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Fixed)
        self.history_table.setColumnWidth(4, 180)
        self.history_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Fixed)
        self.history_table.setColumnWidth(5, 120)
        
        self.history_table.setStyleSheet("""
            QTableWidget {
                border: 1px solid #e0e0e0;
                border-radius: 4px;
                gridline-color: #f0f0f0;
            }
            QTableWidget::item {
                padding: 8px;
            }
            QHeaderView::section {
                background-color: #f8f9fa;
                padding: 8px;
                border: none;
                border-bottom: 2px solid #667eea;
                font-weight: bold;
            }
        """)
        self.history_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.history_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.history_table.itemDoubleClicked.connect(self.on_history_item_double_clicked)
        
        layout.addWidget(self.history_table)
        
        self.history_status = QLabel("共 0 条记录")
        self.history_status.setStyleSheet("color: #666; font-size: 12px;")
        layout.addWidget(self.history_status)
        
        return widget

    def import_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图片",
            "",
            "图片文件 (*.png *.jpg *.jpeg *.bmp *.gif)"
        )
        
        if file_path and self.controller:
            if self.controller.set_current_image(file_path):
                self.display_image(file_path)
                self.recognize_btn.setEnabled(True)
                self.status_label.setText(f"已加载图片: {self.controller.get_image_basename(file_path)}")
                self.results_table.setRowCount(0)
                self._clear_maturity_display()

    def _clear_maturity_display(self):
        self.maturity_status_label.setText("成熟度状态: 待分析")
        self.maturity_status_label.setStyleSheet("color: #666;")
        self.maturity_confidence_label.setText("置信度: -")
        self.maturity_details_text.clear()
        self.maturity_details_text.setPlaceholderText("识别后将显示成熟度分析详情...")
        self.suggestions_text.clear()
        self.suggestions_text.setPlaceholderText("识别后将显示食用建议...")
        self.eat_within_label.setVisible(False)

    def display_image(self, image_path):
        try:
            pixmap = QPixmap(image_path)
            if not pixmap.isNull():
                scaled_pixmap = pixmap.scaled(
                    self.image_label.size() - QSize(20, 20),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                )
                self.image_label.setPixmap(scaled_pixmap)
            else:
                self.image_label.setText("无法加载图片")
        except Exception as e:
            self.image_label.setText(f"加载图片失败: {str(e)}")

    def recognize_image(self):
        if not self.controller:
            return
        
        if not self.controller.get_current_image():
            QMessageBox.warning(self, "警告", "请先导入图片")
            return
        
        try:
            top_k = self.topk_spinbox.value()
            results = self.controller.recognize_image(top_k=top_k)
            
        except ValueError as e:
            QMessageBox.warning(self, "警告", str(e))
        except FileNotFoundError as e:
            QMessageBox.warning(self, "警告", str(e))
        except Exception as e:
            QMessageBox.critical(self, "错误", f"识别失败: {str(e)}")

    def _on_recognition_start(self):
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        self.status_label.setText("正在识别中...")
        QApplication.processEvents()

    def _on_recognition_complete(self, results: List[Dict]):
        self.progress_bar.setVisible(False)
        
        self.results_table.setRowCount(len(results))
        
        for i, result in enumerate(results):
            rank_item = QTableWidgetItem(str(result['rank']))
            rank_item.setTextAlignment(Qt.AlignCenter)
            self.results_table.setItem(i, 0, rank_item)
            
            class_item = QTableWidgetItem(result['class_name'])
            class_item.setTextAlignment(Qt.AlignCenter)
            self.results_table.setItem(i, 1, class_item)
            
            confidence_item = QTableWidgetItem(result['confidence_percent'])
            confidence_item.setTextAlignment(Qt.AlignCenter)
            
            confidence = result['confidence']
            if confidence >= 0.8:
                confidence_item.setForeground(Qt.darkGreen)
            elif confidence >= 0.5:
                confidence_item.setForeground(Qt.darkBlue)
            else:
                confidence_item.setForeground(Qt.darkRed)
            
            self.results_table.setItem(i, 2, confidence_item)
        
        if results:
            best_result = results[0]
            self.status_label.setText(
                f"识别完成: {best_result['class_name']} ({best_result['confidence_percent']})"
            )
        else:
            self.status_label.setText("未能识别出有效结果")
        
        self.load_history()

    def _on_maturity_complete(self, result: MaturityResult):
        self._display_maturity_result(result)

    def _display_maturity_result(self, result: MaturityResult):
        maturity_color = {
            MaturityLevel.UNRIPE: "#3b82f6",
            MaturityLevel.RIPE: "#10b981",
            MaturityLevel.OVERRIPE: "#f59e0b",
            MaturityLevel.SPOILED: "#ef4444",
        }
        
        maturity_emoji = {
            MaturityLevel.UNRIPE: "🌱",
            MaturityLevel.RIPE: "✅",
            MaturityLevel.OVERRIPE: "⚠️",
            MaturityLevel.SPOILED: "🚫",
        }
        
        color = maturity_color.get(result.maturity_level, "#666")
        emoji = maturity_emoji.get(result.maturity_level, "")
        
        self.maturity_status_label.setText(
            f"{emoji} 成熟度状态: {result.maturity_level.value}"
        )
        self.maturity_status_label.setStyleSheet(f"color: {color}; font-weight: bold;")
        
        confidence_percent = result.confidence * 100
        self.maturity_confidence_label.setText(f"置信度: {confidence_percent:.1f}%")
        
        details_text = f"<h3 style='margin: 0 0 10px 0; color: #667eea;'>{result.fruit_name}</h3>"
        details_text += f"<p style='margin: 5px 0;'><strong>表皮状况:</strong> {result.texture_analysis.spot_description}</p>"
        details_text += f"<p style='margin: 5px 0;'><strong>黑斑/瑕疵占比:</strong> {result.texture_analysis.spot_ratio:.1f}%</p>"
        details_text += f"<p style='margin: 5px 0;'><strong>表皮颜色分析:</strong> "
        
        color_ratios = result.color_analysis.color_ratios
        main_colors = []
        for color_name, ratio in color_ratios.items():
            if ratio > 5:
                main_colors.append(f"{color_name} ({ratio:.1f}%)")
        details_text += f"{', '.join(main_colors[:3]) if main_colors else '无法识别主要颜色'}</p>"
        
        details_text += f"<p style='margin: 5px 0;'><strong>详细描述:</strong> {result.detailed_description}</p>"
        
        self.maturity_details_text.setHtml(details_text)
        
        suggestions_text = "<p style='margin: 0 0 10px 0;'><strong>📋 建议:</strong></p>"
        suggestions_text += "<ul style='margin: 0; padding-left: 20px;'>"
        for suggestion in result.suggestions:
            suggestions_text += f"<li style='margin: 5px 0;'>{suggestion}</li>"
        suggestions_text += "</ul>"
        
        self.suggestions_text.setHtml(suggestions_text)
        
        if result.eat_within_days is not None and result.eat_within_days > 0:
            if result.eat_within_days == 1:
                self.eat_within_label.setText(f"⏰ 建议在 {result.eat_within_days} 天内食用")
            else:
                self.eat_within_label.setText(f"⏰ 建议在 {result.eat_within_days} 天内食用")
            self.eat_within_label.setVisible(True)
        elif result.maturity_level == MaturityLevel.SPOILED:
            self.eat_within_label.setText("🚫 已变质，不建议食用")
            self.eat_within_label.setStyleSheet("""
                QLabel {
                    background-color: #f8d7da;
                    border: 1px solid #f5c6cb;
                    border-radius: 4px;
                    padding: 10px;
                    font-weight: bold;
                    font-size: 14px;
                    color: #721c24;
                }
            """)
            self.eat_within_label.setVisible(True)
        else:
            self.eat_within_label.setVisible(False)

    def _on_recognition_error(self, error_msg: str):
        self.progress_bar.setVisible(False)
        self.status_label.setText("识别失败")

    def load_history(self):
        if not self.controller:
            return
        
        try:
            records = self.controller.get_all_history_records()
            self.display_history_records(records)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载历史记录失败: {str(e)}")

    def search_history(self):
        if not self.controller:
            return
        
        try:
            keyword = self.keyword_input.text().strip()
            start_date = self.start_date.date().toString("yyyy-MM-dd") if self.start_date.date() else None
            end_date = self.end_date.date().toString("yyyy-MM-dd") if self.end_date.date() else None
            
            records = self.controller.search_history_records(keyword, start_date, end_date)
            self.display_history_records(records)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"搜索失败: {str(e)}")

    def display_history_records(self, records: List[Dict]):
        self.history_table.setRowCount(len(records))
        
        for i, record in enumerate(records):
            id_item = QTableWidgetItem(str(record['id']))
            id_item.setTextAlignment(Qt.AlignCenter)
            self.history_table.setItem(i, 0, id_item)
            
            path_item = QTableWidgetItem(record['image_path'])
            path_item.setToolTip(record['image_path'])
            self.history_table.setItem(i, 1, path_item)
            
            class_item = QTableWidgetItem(record['predicted_class'])
            class_item.setTextAlignment(Qt.AlignCenter)
            self.history_table.setItem(i, 2, class_item)
            
            confidence_item = QTableWidgetItem(record['confidence_percent'])
            confidence_item.setTextAlignment(Qt.AlignCenter)
            self.history_table.setItem(i, 3, confidence_item)
            
            time_item = QTableWidgetItem(record['timestamp'])
            time_item.setTextAlignment(Qt.AlignCenter)
            self.history_table.setItem(i, 4, time_item)
            
            view_btn = QPushButton("查看图片")
            view_btn.setStyleSheet("""
                QPushButton {
                    background-color: #667eea;
                    color: white;
                    border: none;
                    border-radius: 3px;
                    padding: 5px 10px;
                }
                QPushButton:hover {
                    background-color: #5a6fd6;
                }
            """)
            view_btn.clicked.connect(
                lambda checked, path=record['image_path']: self.view_history_image(path)
            )
            
            self.history_table.setCellWidget(i, 5, view_btn)
        
        self.history_status.setText(f"共 {len(records)} 条记录")

    def view_history_image(self, image_path: str):
        if not self.controller:
            return
        
        if self.controller.image_exists(image_path):
            self.controller.set_current_image(image_path)
            self.display_image(image_path)
            self.recognize_btn.setEnabled(True)
            self.status_label.setText(f"已加载历史图片: {self.controller.get_image_basename(image_path)}")
            self.results_table.setRowCount(0)
            self._clear_maturity_display()
        else:
            QMessageBox.warning(self, "警告", f"图片文件不存在: {image_path}")

    def on_history_item_double_clicked(self, item):
        row = item.row()
        path_item = self.history_table.item(row, 1)
        if path_item:
            image_path = path_item.text()
            self.view_history_image(image_path)

    def delete_selected_records(self):
        if not self.controller:
            return
        
        selected_rows = set()
        for item in self.history_table.selectedItems():
            selected_rows.add(item.row())
        
        if not selected_rows:
            QMessageBox.information(self, "提示", "请先选择要删除的记录")
            return
        
        reply = QMessageBox.question(
            self,
            "确认删除",
            f"确定要删除选中的 {len(selected_rows)} 条记录吗？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            try:
                record_ids = []
                for row in selected_rows:
                    id_item = self.history_table.item(row, 0)
                    if id_item:
                        record_ids.append(int(id_item.text()))
                
                deleted_count = self.controller.delete_history_records(record_ids)
                self.load_history()
                QMessageBox.information(self, "成功", f"已删除 {deleted_count} 条记录")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"删除失败: {str(e)}")

    def clear_all_records(self):
        if not self.controller:
            return
        
        reply = QMessageBox.question(
            self,
            "确认清空",
            "确定要清空所有历史记录吗？此操作不可恢复！",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            try:
                deleted_count = self.controller.clear_all_history_records()
                self.load_history()
                QMessageBox.information(self, "成功", f"已清空 {deleted_count} 条记录")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"清空失败: {str(e)}")
