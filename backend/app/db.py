from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.core.config import DATABASE_URL

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _ensure_columns(inspector, table_name: str, migrations: dict[str, str]):
    if table_name not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns(table_name)}
    with engine.begin() as connection:
        for column, sql_type in migrations.items():
            if column not in columns:
                connection.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {column} {sql_type}"))


def migrate_schema():
    Base.metadata.create_all(bind=engine)
    inspector = inspect(engine)
    _ensure_columns(inspector, "predictions", {
        "abandonment_probability": "FLOAT",
        "predicted_cart_abandoned": "BOOLEAN",
        "inference_latency_ms": "FLOAT",
        "dataset_version": "VARCHAR(40) DEFAULT 'legacy'",
    })
    _ensure_columns(inspector, "uploaded_datasets", {
        "active_run_id": "VARCHAR(64)",
    })
    _ensure_columns(inspector, "universal_training_runs", {
        "dataset_sha256": "VARCHAR(64)",
        "progress_json": "JSON",
        "error_message": "VARCHAR(1000)",
    })
