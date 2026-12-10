"""不依赖当前工作目录的本机实验启动器。"""
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from lab.__main__ import main
    main()
