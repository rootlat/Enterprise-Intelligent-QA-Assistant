from typing import List, Optional
from sqlalchemy.orm import Session

from app.models.category import Category
from app.models.document import Document


def create_category(
    db: Session,
    name: str,
    description: Optional[str] = None,
    owner_id: Optional[int] = None,
    is_global: bool = True
) -> Category:
    """
    创建分类

    Args:
        db: 数据库会话
        name: 分类名称（唯一）
        description: 分类描述
        owner_id: 创建者ID（NULL 表示系统预设）
        is_global: 是否全局可见

    Returns:
        创建的分类对象

    Raises:
        ValueError: 分类名称已存在
    """
    existing = get_category_by_name(db, name)
    if existing:
        raise ValueError(f"分类名称已存在: {name}")

    category = Category(
        name=name,
        description=description,
        owner_id=owner_id,
        is_global=is_global
    )
    db.add(category)
    db.commit()
    db.refresh(category)
    return category


def get_category_by_id(db: Session, category_id: int) -> Optional[Category]:
    """根据ID获取分类"""
    return db.query(Category).filter(Category.id == category_id).first()


def get_category_by_name(db: Session, name: str) -> Optional[Category]:
    """根据名称获取分类"""
    return db.query(Category).filter(Category.name == name).first()


def get_or_create_category(
    db: Session,
    name: str,
    description: Optional[str] = None,
    owner_id: Optional[int] = None,
    is_global: bool = True
) -> Category:
    """
    获取或创建分类（若名称已存在则返回已有分类）

    Args:
        db: 数据库会话
        name: 分类名称
        description: 分类描述
        owner_id: 创建者ID
        is_global: 是否全局可见

    Returns:
        分类对象
    """
    existing = get_category_by_name(db, name)
    if existing:
        return existing
    return create_category(db, name=name, description=description, owner_id=owner_id, is_global=is_global)


def list_categories(
    db: Session,
    user_id: Optional[int] = None,
    is_admin: bool = False,
    include_document_count: bool = False
) -> List[Category]:
    """
    获取用户可见的所有分类列表

    权限规则：
    - 管理员：所有分类
    - 普通用户：全局分类 + 自己创建的分类

    Args:
        db: 数据库会话
        user_id: 用户ID
        is_admin: 是否管理员
        include_document_count: 是否在 to_dict 中包含文档数量

    Returns:
        分类列表
    """
    query = db.query(Category)
    if not is_admin and user_id:
        query = query.filter(
            (Category.is_global == True) | (Category.owner_id == user_id)
        )
    return query.order_by(Category.name.asc()).all()


def update_category(
    db: Session,
    category_id: int,
    name: Optional[str] = None,
    description: Optional[str] = None
) -> Optional[Category]:
    """
    更新分类信息

    Args:
        db: 数据库会话
        category_id: 分类ID
        name: 新名称（可选）
        description: 新描述（可选）

    Returns:
        更新后的分类对象或None

    Raises:
        ValueError: 新名称与其他分类冲突
    """
    category = get_category_by_id(db, category_id)
    if not category:
        return None

    if name and name != category.name:
        existing = get_category_by_name(db, name)
        if existing and existing.id != category_id:
            raise ValueError(f"分类名称已被占用: {name}")
        category.name = name

    if description is not None:
        category.description = description

    db.commit()
    db.refresh(category)
    return category


def delete_category(db: Session, category_id: int, reassign_to: Optional[int] = None) -> bool:
    """
    删除分类

    Args:
        db: 数据库会话
        category_id: 要删除的分类ID
        reassign_to: 删除分类后，将该分类下的文档迁移到此分类ID（NULL 表示设为未分类）

    Returns:
        是否删除成功

    Raises:
        ValueError: reassign_to 指定的分类不存在
    """
    category = get_category_by_id(db, category_id)
    if not category:
        return False

    # 处理该分类下的文档
    docs = db.query(Document).filter(Document.category_id == category_id).all()
    for doc in docs:
        doc.category_id = reassign_to

    db.delete(category)
    db.commit()
    return True


def get_category_document_count(db: Session, category_id: int, user_id: Optional[int] = None, is_admin: bool = False) -> int:
    """
    获取分类下的文档数量（按用户可见范围统计）

    Args:
        db: 数据库会话
        category_id: 分类ID
        user_id: 用户ID
        is_admin: 是否管理员

    Returns:
        文档数量
    """
    query = db.query(Document).filter(Document.category_id == category_id)
    if not is_admin and user_id:
        query = query.filter(
            (Document.is_global == True) | (Document.owner_id == user_id)
        )
    return query.count()
