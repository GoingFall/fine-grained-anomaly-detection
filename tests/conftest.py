# 共用 fixture：如需从项目根运行，可设置 PYTHONPATH=experiments/fine_grained_anomaly/src
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent / "src"
if str(root) not in sys.path:
    sys.path.insert(0, str(root))
