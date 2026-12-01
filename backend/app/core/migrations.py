"""轻量、可追踪的数据库迁移工具。

迁移按版本号顺序执行，执行记录保存在 ``schema_migrations``。每个迁移都必须
具有幂等性，以便在已有数据库、开发库或异常中断后重复运行。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection, Engine

from app.utils.logger import logger


MigrationFunc = Callable[[Connection], None]


@dataclass(frozen=True)
class Migration:
    version: str
    description: str
    upgrade: MigrationFunc


def _column_names(connection: Connection, table_name: str) -> set[str]:
    return {column["name"] for column in inspect(connection).get_columns(table_name)}


def _index_names(connection: Connection, table_name: str) -> set[str]:
    return {index["name"] for index in inspect(connection).get_indexes(table_name)}


def _migrate_document_columns(connection: Connection) -> None:
    """补齐文档启用状态、分类外键和旧分类数据。"""
    columns = _column_names(connection, "documents")
    if "is_enabled" not in columns:
        connection.execute(
            text(
                "ALTER TABLE documents "
                "ADD COLUMN is_enabled BOOLEAN NOT NULL DEFAULT 1"
            )
        )

    columns = _column_names(connection, "documents")
    if "category_id" not in columns:
        connection.execute(
            text("ALTER TABLE documents ADD COLUMN category_id INTEGER NULL")
        )

    if "ix_documents_category_id" not in _index_names(connection, "documents"):
        connection.execute(
            text(
                "CREATE INDEX ix_documents_category_id "
                "ON documents(category_id)"
            )
        )

    if "category" not in _column_names(connection, "documents"):
        return

    category_rows = connection.execute(
        text(
            "SELECT DISTINCT category FROM documents "
            "WHERE category IS NOT NULL AND category != ''"
        )
    ).fetchall()
    for (category_name,) in category_rows:
        category_id = connection.execute(
            text("SELECT id FROM categories WHERE name = :name"),
            {"name": category_name},
        ).scalar()
        if category_id is None:
            result = connection.execute(
                text(
                    "INSERT INTO categories (name, owner_id, is_global) "
                    "VALUES (:name, NULL, 1)"
                ),
                {"name": category_name},
            )
            category_id = result.lastrowid
        connection.execute(
            text(
                "UPDATE documents SET category_id = :category_id "
                "WHERE category = :name"
            ),
            {"category_id": category_id, "name": category_name},
        )


MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version="0001_document_lifecycle",
        description="补齐文档启用状态、分类外键和旧分类数据",
        upgrade=_migrate_document_columns,
    ),
)


def _ensure_migration_table(connection: Connection) -> None:
    connection.execute(
        text(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "version VARCHAR(128) PRIMARY KEY, "
            "description VARCHAR(255) NOT NULL, "
            "applied_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
    )


def get_applied_migrations(engine: Engine) -> set[str]:
    with engine.connect() as connection:
        _ensure_migration_table(connection)
        connection.commit()
        rows = connection.execute(text("SELECT version FROM schema_migrations")).fetchall()
    return {row[0] for row in rows}


def run_migrations(engine: Engine) -> list[str]:
    """执行尚未应用的迁移，返回本次新应用的版本列表。"""
    applied = get_applied_migrations(engine)
    newly_applied = []
    for migration in MIGRATIONS:
        if migration.version in applied:
            continue
        with engine.begin() as connection:
            migration.upgrade(connection)
            connection.execute(
                text(
                    "INSERT INTO schema_migrations (version, description) "
                    "VALUES (:version, :description)"
                ),
                {
                    "version": migration.version,
                    "description": migration.description,
                },
            )
        newly_applied.append(migration.version)
        logger.info(
            "数据库迁移完成: %s - %s",
            migration.version,
            migration.description,
        )
    return newly_applied


if __name__ == "__main__":
    from app.core.database import engine

    versions = run_migrations(engine)
    if versions:
        print("已应用迁移:", ", ".join(versions))
    else:
        print("数据库已是最新版本")
