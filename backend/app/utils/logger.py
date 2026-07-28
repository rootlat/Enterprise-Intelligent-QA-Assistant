import logging
import sys
import os
from datetime import datetime, date

# 计算 backend 根目录（本文件位于 backend/app/utils/logger.py）
# 使用绝对路径定位 logs/ 目录，避免依赖运行时工作目录
BACKEND_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LOG_DIR = os.path.join(BACKEND_ROOT, "app", "logs")

# 确保日志目录存在
os.makedirs(LOG_DIR, exist_ok=True)

logger = logging.getLogger("app")
logger.setLevel(logging.DEBUG)

# 防止日志向上传播到 root logger（避免重复打印）
logger.propagate = False

formatter = logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

# Windows 下强制使用 UTF-8 编码输出，避免 GBK 编码错误
if os.name == 'nt':
    import io
    stream = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
else:
    stream = sys.stdout

# 控制台输出：INFO 及以上级别
stream_handler = logging.StreamHandler(stream)
stream_handler.setFormatter(formatter)
stream_handler.setLevel(logging.INFO)
logger.addHandler(stream_handler)


class DailyFileHandler(logging.FileHandler):
    """每天一个日志文件，文件名格式 app-YYYY-MM-DD.log，自动清理过期文件"""

    def __init__(self, log_dir, prefix="app", backupCount=30, encoding="utf-8"):
        self.log_dir = log_dir
        self.prefix = prefix
        self.backupCount = backupCount
        self.current_date = date.today()
        filename = os.path.join(log_dir, f"{prefix}-{self.current_date}.log")
        super().__init__(filename, encoding=encoding)
        self._cleanup_old_files()

    def emit(self, record):
        # 日期变化时切换到新文件
        today = date.today()
        if today != self.current_date:
            self.current_date = today
            self.stream.close()
            self.baseFilename = os.path.join(self.log_dir, f"{self.prefix}-{today}.log")
            if not self.delay:
                self.stream = self._open()
            self._cleanup_old_files()
        super().emit(record)

    def _cleanup_old_files(self):
        """删除超过保留天数的旧日志文件"""
        try:
            file_names = os.listdir(self.log_dir)
            prefix_dash = self.prefix + "-"
            old_files = []
            for fn in file_names:
                if fn.startswith(prefix_dash) and fn.endswith(".log"):
                    date_str = fn[len(prefix_dash):-4]
                    try:
                        datetime.strptime(date_str, "%Y-%m-%d")
                        old_files.append(fn)
                    except ValueError:
                        continue
            old_files.sort()
            if len(old_files) > self.backupCount:
                for f in old_files[:len(old_files) - self.backupCount]:
                    try:
                        os.remove(os.path.join(self.log_dir, f))
                    except OSError:
                        pass
        except Exception:
            pass


# 文件输出：每天一个文件，保留 30 天，UTF-8 编码（DEBUG 及以上全量记录）
file_handler = DailyFileHandler(
    log_dir=LOG_DIR,
    prefix="app",
    backupCount=30,
    encoding="utf-8",
)
file_handler.setFormatter(formatter)
file_handler.setLevel(logging.DEBUG)
logger.addHandler(file_handler)
