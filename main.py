"""
RobotLab GUI entry point.
"""
import os
import sys

# Ensure the project root is on sys.path when run from any CWD.
sys.path.insert(0, os.path.dirname(__file__))

from utils.logger import log

log.info("Application starting")

from visualization.gui import main

if __name__ == "__main__":
    main()
