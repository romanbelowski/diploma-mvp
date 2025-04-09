"""
Main entry point for the aerial imagery object detection system
"""

import sys
from PyQt6.QtWidgets import QApplication
from ui.interface import MainWindow

def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main() 