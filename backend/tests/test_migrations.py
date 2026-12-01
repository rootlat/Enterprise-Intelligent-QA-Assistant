from sqlalchemy import create_engine, inspect, text

from app.core.migrations import run_migrations


def test_migrations_are_versioned_and_idempotent(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'migration.db'}")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE categories (id INTEGER PRIMARY KEY, name VARCHAR(100), owner_id INTEGER, is_global BOOLEAN)"))
        connection.execute(text("CREATE TABLE documents (id INTEGER PRIMARY KEY, category VARCHAR(100))"))
        connection.execute(text("INSERT INTO documents (category) VALUES ('制度')"))

    first_run = run_migrations(engine)
    second_run = run_migrations(engine)

    assert first_run == ["0001_document_lifecycle"]
    assert second_run == []
    columns = {column["name"] for column in inspect(engine).get_columns("documents")}
    assert {"is_enabled", "category_id"}.issubset(columns)
    with engine.connect() as connection:
        row = connection.execute(
            text("SELECT d.is_enabled, c.name FROM documents d JOIN categories c ON c.id = d.category_id")
        ).one()
        applied = connection.execute(text("SELECT COUNT(*) FROM schema_migrations")).scalar_one()
    assert row[0] in (1, True)
    assert row[1] == "制度"
    assert applied == 1
