"""
Logging utility.
Creates a persistent session log under logs/session.log.
"""
import logging
import os
from datetime import datetime

os.makedirs("logs", exist_ok=True)

_fmt = logging.Formatter(
    "[%(asctime)s] %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

_fh = logging.FileHandler("logs/session.log", encoding="utf-8")
_fh.setFormatter(_fmt)

_ch = logging.StreamHandler()
_ch.setFormatter(_fmt)
_ch.setLevel(logging.WARNING)

log = logging.getLogger("robotics")
log.setLevel(logging.DEBUG)
log.addHandler(_fh)
log.addHandler(_ch)
log.propagate = False

log.info("Session started %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
