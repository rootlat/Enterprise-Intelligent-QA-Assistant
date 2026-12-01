import os
import hashlib
from typing import Optional, Tuple


def calculate_file_hash(file_path: str, hash_algorithm: str = "md5") -> str:
    """
    计算文件的哈希值
    
    优化策略：
    1. 使用分块读取，避免一次性加载大文件到内存
    2. 支持多种哈希算法（MD5、SHA256等）
    3. 返回小写十六进制字符串
    
    Args:
        file_path: 文件路径
        hash_algorithm: 哈希算法（md5/sha256/sha512）
    
    Returns:
        哈希值字符串
    
    Raises:
        FileNotFoundError: 文件不存在
        IOError: 文件读取失败
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    hash_obj = hashlib.new(hash_algorithm)
    chunk_size = 64 * 1024  # 64KB分块
    
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            hash_obj.update(chunk)
    
    return hash_obj.hexdigest().lower()


def calculate_content_hash(content: bytes, hash_algorithm: str = "md5") -> str:
    """
    计算内容的哈希值（用于内存中的文件内容）
    
    Args:
        content: 文件内容（字节）
        hash_algorithm: 哈希算法
    
    Returns:
        哈希值字符串
    """
    hash_obj = hashlib.new(hash_algorithm)
    hash_obj.update(content)
    return hash_obj.hexdigest().lower()


def generate_safe_filename(original_filename: str) -> Tuple[str, str]:
    """
    生成安全的存储文件名（保留原始文件名）

    安全策略：
    1. 使用 os.path.basename() 去除目录路径，防止路径遍历攻击
    2. 过滤 Windows 文件名非法字符（< > : " / \\ | ? *）
    3. 保留中文、字母、数字、点、下划线、连字符
    4. 保留文件扩展名

    Args:
        original_filename: 原始文件名

    Returns:
        (安全文件名, 扩展名)
    """
    # 提取扩展名
    _, ext = os.path.splitext(original_filename)
    ext = ext.lower()

    # 取 basename 防止路径遍历
    basename = os.path.basename(original_filename)
    name_without_ext = os.path.splitext(basename)[0]

    # 过滤 Windows 非法字符，保留中文、字母、数字、._- 和空格
    illegal_chars = '<>:"/\\|?*\x00'
    safe_name_part = "".join(c for c in name_without_ext if c not in illegal_chars).strip()

    # 去除结尾的点号（Windows 不允许）
    safe_name_part = safe_name_part.rstrip('.')

    # 如果过滤后为空，使用默认名
    if not safe_name_part:
        safe_name_part = "未命名"

    safe_name = f"{safe_name_part}{ext}"
    return safe_name, ext


def get_file_size(file_path: str) -> int:
    """
    获取文件大小（字节）
    
    Args:
        file_path: 文件路径
    
    Returns:
        文件大小
    
    Raises:
        FileNotFoundError: 文件不存在
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    return os.path.getsize(file_path)


def validate_file_type(file_path: str, allowed_extensions: Optional[list] = None) -> bool:
    """
    验证文件类型是否允许
    
    Args:
        file_path: 文件路径
        allowed_extensions: 允许的扩展名列表，如 [".pdf", ".docx"]
    
    Returns:
        是否允许
    """
    if allowed_extensions is None:
        allowed_extensions = [".txt", ".md", ".pdf", ".docx", ".doc"]
    
    _, ext = os.path.splitext(file_path)
    return ext.lower() in allowed_extensions


def save_uploaded_file(
    content: bytes,
    original_filename: str,
    upload_dir: str = None
) -> Tuple[str, str]:
    """
    保存上传的文件（使用原始文件名，遇重名自动追加序号）

    Args:
        content: 文件内容（字节）
        original_filename: 原始文件名
        upload_dir: 上传目录（默认从环境变量 UPLOAD_DIR 读取）

    Returns:
        (存储路径, 安全文件名)
    """
    if upload_dir is None:
        upload_dir = os.getenv('UPLOAD_DIR', './app/uploads')
    upload_dir = os.path.abspath(upload_dir)
    os.makedirs(upload_dir, exist_ok=True)

    safe_name, ext = generate_safe_filename(original_filename)
    file_path = os.path.abspath(os.path.join(upload_dir, safe_name))

    # 文件名冲突时追加序号：姓名.txt → 姓名_1.txt → 姓名_2.txt
    if os.path.exists(file_path):
        name_part = os.path.splitext(safe_name)[0]
        counter = 1
        while os.path.exists(file_path):
            safe_name = f"{name_part}_{counter}{ext}"
            file_path = os.path.abspath(os.path.join(upload_dir, safe_name))
            counter += 1

    with open(file_path, "wb") as f:
        f.write(content)

    return file_path, safe_name


def delete_file(file_path: str) -> bool:
    """
    删除文件
    
    Args:
        file_path: 文件路径
    
    Returns:
        是否删除成功
    """
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
            return True
        except OSError:
            return False
    return False


def format_file_size(bytes_size: int) -> str:
    """
    格式化文件大小为可读字符串
    
    Args:
        bytes_size: 文件大小（字节）
    
    Returns:
        格式化后的字符串，如 "1.5 MB"
    """
    if bytes_size < 1024:
        return f"{bytes_size} B"
    elif bytes_size < 1024 * 1024:
        return f"{bytes_size / 1024:.2f} KB"
    elif bytes_size < 1024 * 1024 * 1024:
        return f"{bytes_size / (1024 * 1024):.2f} MB"
    else:
        return f"{bytes_size / (1024 * 1024 * 1024):.2f} GB"
