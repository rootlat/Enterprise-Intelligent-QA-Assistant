from typing import List, Optional
from sqlalchemy.orm import Session

from app.models.document import Document, DocumentStatus, DocumentSource


def create_document(
    db: Session,
    file_name: str,
    file_path: str,
    file_hash: str,
    file_size: int,
    file_ext: str,
    owner_id: Optional[int] = None,
    is_global: bool = False,
    source_type: str = DocumentSource.UPLOAD,
    category_id: Optional[int] = None
) -> Document:
    """
    创建文档记录

    Args:
        db: 数据库会话
        file_name: 原始文件名
        file_path: 存储路径
        file_hash: 文件MD5哈希
        file_size: 文件大小（字节）
        file_ext: 文件扩展名
        owner_id: 上传用户ID
        is_global: 是否全局文档
        source_type: 来源类型
        category_id: 分类ID（外键关联categories表）

    Returns:
        创建的文档对象
    """
    document = Document(
        file_name=file_name,
        file_path=file_path,
        file_hash=file_hash,
        file_size=file_size,
        file_ext=file_ext,
        owner_id=owner_id,
        is_global=is_global,
        source_type=source_type,
        category_id=category_id,
        status=DocumentStatus.UPLOADED
    )
    db.add(document)
    db.commit()
    db.refresh(document)
    return document


def upsert_document(
    db: Session,
    *,
    file_name: str,
    file_path: str,
    file_hash: str,
    file_size: int,
    file_ext: str,
    owner_id: Optional[int] = None,
    is_global: bool = False,
    source_type: str = DocumentSource.UPLOAD,
    category_id: Optional[int] = None,
) -> Document:
    """按文件路径幂等创建或更新文档元数据。"""
    document = get_document_by_path(db, file_path)
    if document is None:
        return create_document(
            db=db,
            file_name=file_name,
            file_path=file_path,
            file_hash=file_hash,
            file_size=file_size,
            file_ext=file_ext,
            owner_id=owner_id,
            is_global=is_global,
            source_type=source_type,
            category_id=category_id,
        )

    document.file_name = file_name
    document.file_hash = file_hash
    document.file_size = file_size
    document.file_ext = file_ext
    document.owner_id = owner_id
    document.is_global = is_global
    document.source_type = source_type
    document.category_id = category_id
    db.commit()
    db.refresh(document)
    return document


def get_document_by_id(db: Session, document_id: int) -> Optional[Document]:
    """
    根据ID获取文档
    
    Args:
        db: 数据库会话
        document_id: 文档ID
    
    Returns:
        文档对象或None
    """
    return db.query(Document).filter(Document.id == document_id).first()


def get_document_by_hash(db: Session, file_hash: str) -> Optional[Document]:
    """
    根据文件哈希获取文档（用于去重检测）
    
    Args:
        db: 数据库会话
        file_hash: 文件MD5哈希
    
    Returns:
        匹配的文档对象或None
    """
    return db.query(Document).filter(Document.file_hash == file_hash).first()


def get_documents_by_hash(db: Session, file_hash: str) -> List[Document]:
    """
    获取所有相同哈希的文档（可能有多个不同用户上传）
    
    Args:
        db: 数据库会话
        file_hash: 文件MD5哈希
    
    Returns:
        文档列表
    """
    return db.query(Document).filter(Document.file_hash == file_hash).all()


def get_user_documents(
    db: Session,
    user_id: int,
    is_admin: bool = False,
    status: Optional[str] = None,
    source_type: Optional[str] = None,
    category_id: Optional[int] = None,
    is_enabled: Optional[bool] = None,
    search: Optional[str] = None
) -> List[Document]:
    """
    获取用户可见的文档列表

    权限规则：
    - 普通用户：全局文档 + 自己上传的文档
    - 管理员：所有文档

    Args:
        db: 数据库会话
        user_id: 用户ID
        is_admin: 是否管理员
        status: 状态过滤（可选）
        source_type: 来源类型过滤（可选）
        category_id: 分类ID过滤（可选，传 0 表示未分类）
        is_enabled: 启用状态过滤（可选）
        search: 文件名模糊搜索（可选）

    Returns:
        文档列表
    """
    query = db.query(Document)

    if not is_admin:
        query = query.filter(
            (Document.is_global == True) | (Document.owner_id == user_id)
        )

    if status:
        query = query.filter(Document.status == status)

    if source_type:
        query = query.filter(Document.source_type == source_type)

    if category_id is not None:
        if category_id == 0:
            # 0 表示未分类
            query = query.filter(Document.category_id == None)
        else:
            query = query.filter(Document.category_id == category_id)

    if is_enabled is not None:
        query = query.filter(Document.is_enabled == is_enabled)

    if search:
        query = query.filter(Document.file_name.ilike(f"%{search}%"))

    return query.order_by(Document.created_at.desc()).all()


def check_duplicate_upload(
    db: Session,
    file_hash: str,
    user_id: int,
    is_admin: bool = False
) -> Optional[Document]:
    """
    检查是否重复上传
    
    去重逻辑：
    1. 查找相同哈希的文档
    2. 如果找到全局文档且已索引，则跳过（所有用户都能看到）
    3. 如果找到同一用户上传的文档且已索引，则跳过（重复上传）
    4. 管理员可以看到所有重复，但仍应避免重复索引
    
    Args:
        db: 数据库会话
        file_hash: 文件MD5哈希
        user_id: 当前用户ID
        is_admin: 是否管理员
    
    Returns:
        重复的文档对象（如果存在），否则返回None
    """
    documents = get_documents_by_hash(db, file_hash)
    
    for doc in documents:
        # 如果是全局文档且已索引，所有用户都能看到，不需要重复上传
        if doc.is_global and doc.status == DocumentStatus.INDEXED:
            return doc
        
        # 如果是当前用户自己上传的且已索引，属于重复上传
        if doc.owner_id == user_id and doc.status == DocumentStatus.INDEXED:
            return doc
        
        # 管理员可以看到其他用户的文档，但如果已索引也不需要重复
        if is_admin and doc.status == DocumentStatus.INDEXED:
            return doc
    
    return None


def update_document_status(
    db: Session,
    document_id: int,
    status: str,
    index_count: int = None,
    error_message: str = None
) -> Optional[Document]:
    """
    更新文档状态
    
    Args:
        db: 数据库会话
        document_id: 文档ID
        status: 新状态
        index_count: 索引节点数（可选）
        error_message: 错误信息（可选）
    
    Returns:
        更新后的文档对象或None
    """
    document = get_document_by_id(db, document_id)
    if not document:
        return None
    
    document.status = status
    if index_count is not None:
        document.index_count = index_count
    if error_message is not None:
        document.error_message = error_message
    
    db.commit()
    db.refresh(document)
    return document


def delete_document(db: Session, document_id: int) -> bool:
    """
    删除文档记录
    
    Args:
        db: 数据库会话
        document_id: 文档ID
    
    Returns:
        是否删除成功
    """
    document = get_document_by_id(db, document_id)
    if not document:
        return False
    
    db.delete(document)
    db.commit()
    return True


def delete_documents_by_owner(db: Session, owner_id: int) -> int:
    """
    删除指定用户的所有文档（不包括全局文档）
    
    Args:
        db: 数据库会话
        owner_id: 用户ID
    
    Returns:
        删除的文档数量
    """
    count = db.query(Document).filter(
        Document.owner_id == owner_id,
        Document.is_global == False
    ).delete(synchronize_session=False)
    db.commit()
    return count


def get_documents_stats(
    db: Session,
    user_id: int = None,
    is_admin: bool = False
) -> dict:
    """
    获取文档统计信息
    
    Args:
        db: 数据库会话
        user_id: 用户ID（可选）
        is_admin: 是否管理员
    
    Returns:
        统计信息字典
    """
    def _base_query():
        q = db.query(Document)
        if user_id and not is_admin:
            q = q.filter(
                (Document.is_global == True) | (Document.owner_id == user_id)
            )
        return q

    total = _base_query().count()
    indexed_count = _base_query().filter(Document.status == DocumentStatus.INDEXED).count()
    uploaded_count = _base_query().filter(Document.status == DocumentStatus.UPLOADED).count()
    indexing_count = _base_query().filter(Document.status == DocumentStatus.INDEXING).count()
    failed_count = _base_query().filter(Document.status == DocumentStatus.FAILED).count()
    global_count = _base_query().filter(Document.is_global == True).count()
    personal_count = _base_query().filter(Document.is_global == False).count()
    enabled_count = _base_query().filter(Document.is_enabled == True).count()
    disabled_count = _base_query().filter(Document.is_enabled == False).count()

    return {
        "total": total,
        "indexed": indexed_count,
        "uploaded": uploaded_count,
        "indexing": indexing_count,
        "failed": failed_count,
        "global": global_count,
        "personal": personal_count,
        "enabled": enabled_count,
        "disabled": disabled_count
    }


def get_document_by_path(db: Session, file_path: str) -> Optional[Document]:
    """
    根据存储路径获取文档
    
    Args:
        db: 数据库会话
        file_path: 存储路径
    
    Returns:
        文档对象或None
    """
    return db.query(Document).filter(Document.file_path == file_path).first()


def set_document_enabled(db: Session, document_id: int, is_enabled: bool) -> Optional[Document]:
    """
    设置文档启用/禁用状态（禁用后不参与检索）

    Args:
        db: 数据库会话
        document_id: 文档ID
        is_enabled: 是否启用

    Returns:
        更新后的文档对象或None
    """
    document = get_document_by_id(db, document_id)
    if not document:
        return None
    document.is_enabled = is_enabled
    db.commit()
    db.refresh(document)
    return document


def get_documents_by_user_access(
    db: Session,
    user_id: int,
    is_admin: bool = False
) -> List[Document]:
    """
    获取用户有权访问的已索引文档列表（用于检索过滤）
    
    权限规则：
    - 普通用户：全局文档（包括预设文档owner_id=None） + 自己上传的文档
    - 管理员：所有已索引文档
    
    Args:
        db: 数据库会话
        user_id: 用户ID
        is_admin: 是否管理员
    
    Returns:
        用户有权访问的已索引文档列表
    """
    query = db.query(Document).filter(
        Document.status == DocumentStatus.INDEXED,
        Document.is_enabled == True
    )
    
    if not is_admin:
        # 普通用户：全局文档（is_global=True）或者自己上传的文档（owner_id=user_id）
        # 注意：预设文档的owner_id可能为None，但is_global=True
        query = query.filter(
            (Document.is_global == True) | (Document.owner_id == user_id)
        )
    
    return query.all()


def delete_all_documents(db: Session):
    """删除所有文档记录（慎用）"""
    from sqlalchemy import text
    db.execute(text("DELETE FROM documents"))
    db.commit()


def update_document_category(db: Session, document_id: int, category_id: Optional[int]) -> Optional[Document]:
    """
    更新文档的分类

    Args:
        db: 数据库会话
        document_id: 文档ID
        category_id: 分类ID（NULL 表示设为未分类）

    Returns:
        更新后的文档对象或None
    """
    document = get_document_by_id(db, document_id)
    if not document:
        return None
    document.category_id = category_id
    db.commit()
    db.refresh(document)
    return document
