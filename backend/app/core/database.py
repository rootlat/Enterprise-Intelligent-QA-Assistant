import os

from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

DATABASE_URL = f"mysql+pymysql://{os.getenv('MYSQL_USER', 'root')}:{os.getenv('MYSQL_PASSWORD', '123456')}@{os.getenv('MYSQL_HOST', '127.0.0.1')}:{os.getenv('MYSQL_PORT', '3306')}/{os.getenv('MYSQL_DATABASE', 'enterprise_rag_db')}?charset={os.getenv('MYSQL_CHARSET', 'utf8mb4')}"

engine = create_engine(
    DATABASE_URL,
    echo=os.getenv('MYSQL_ECHO', 'false').lower() == 'true',
    pool_size=int(os.getenv('MYSQL_POOL_SIZE', '10')),
    max_overflow=int(os.getenv('MYSQL_MAX_OVERFLOW', '20')),
    pool_pre_ping=True
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()