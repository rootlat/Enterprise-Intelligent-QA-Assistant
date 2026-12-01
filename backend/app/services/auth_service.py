import json
import os
from datetime import timedelta
from typing import Optional
from jose import jwt, JWTError

from fastapi import HTTPException, status
from passlib.context import CryptContext
from sqlalchemy.orm import Session

from app.core.redis import redis_client
from app.dependencies.auth import create_access_token, create_refresh_token, get_jwt_secret_key
from app.crud.user_crud import (
    get_user_by_email,
    get_user_by_username,
    get_user_by_id,
    create_user,
    update_user,
    delete_user
)
from app.models.user import User, UserCreate, UserUpdate

pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")


def _cache_user(user: User) -> None:
    """写入用户缓存；Redis 不可用时静默降级，不影响主流程。"""
    try:
        user_data = {
            k: v for k, v in user.__dict__.items()
            if not k.startswith('_sa_') and k != 'hashed_password'
        }
        redis_client.setex(
            f"user:{user.id}",
            int(os.getenv('REDIS_EXPIRE_TIME', '3600')),
            json.dumps(user_data, default=str)
        )
    except Exception:
        pass


def _cache_delete(*keys: str) -> None:
    """删除缓存键；Redis 不可用时静默降级。"""
    try:
        redis_client.delete(*keys)
    except Exception:
        pass


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)


def get_password_hash(password: str) -> str:
    return pwd_context.hash(password)


def register_user(db: Session, user_create: UserCreate) -> User:
    db_user = get_user_by_email(db, email=user_create.email)
    if db_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered"
        )

    db_user = get_user_by_username(db, username=user_create.username)
    if db_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already registered"
        )

    hashed_password = get_password_hash(user_create.password)
    user_create.password = hashed_password
    user = create_user(db, user_create)
    _cache_user(user)

    return user


def authenticate_user(db: Session, username_or_email: str, password: str) -> Optional[User]:
    user = get_user_by_username(db, username_or_email)
    if not user:
        user = get_user_by_email(db, username_or_email)
        if not user:
            return None

    if not verify_password(password, user.hashed_password):
        return None

    if not user.is_active:
        return None

    return user


def login_user(db: Session, username_or_email: str, password: str):
    user = authenticate_user(db, username_or_email, password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username/email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token_expires = timedelta(minutes=int(os.getenv('JWT_ACCESS_TOKEN_EXPIRE_MINUTES', '60')))
    access_token = create_access_token(
        data={"sub": user.id}, expires_delta=access_token_expires
    )
    refresh_token = create_refresh_token(data={"sub": user.id})

    try:
        redis_client.setex(
            f"refresh_token:{user.id}",
            int(os.getenv('REDIS_EXPIRE_TIME', '3600')) * 24 * 7,
            refresh_token
        )
    except Exception:
        # Redis 不可用时不阻断登录（将无法校验 refresh token 是否已被吊销）
        pass

    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer"
    }


def refresh_user_token(db: Session, refresh_token: str):
    try:
        payload = jwt.decode(refresh_token, get_jwt_secret_key(), algorithms=[os.getenv('JWT_ALGORITHM', 'HS256')])
        user_id: int = payload.get("sub")
        if user_id is None:
            raise HTTPException(status_code=401, detail="Invalid refresh token")
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid refresh token")

    try:
        stored_refresh_token = redis_client.get(f"refresh_token:{user_id}")
    except Exception:
        # Redis 不可用时跳过吊销校验，仅依赖 JWT 自身签名与有效期
        stored_refresh_token = None

    if stored_refresh_token is not None and stored_refresh_token != refresh_token:
        raise HTTPException(status_code=401, detail="Refresh token not found")

    user = get_user_by_id(db, user_id)
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="User not found or inactive")

    access_token_expires = timedelta(minutes=int(os.getenv('JWT_ACCESS_TOKEN_EXPIRE_MINUTES', '60')))
    access_token = create_access_token(
        data={"sub": user.id}, expires_delta=access_token_expires
    )

    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer"
    }


def update_user_info(db: Session, user_id: int, user_update: UserUpdate) -> User:
    user = get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    if user_update.email:
        existing_user = get_user_by_email(db, user_update.email)
        if existing_user and existing_user.id != user_id:
            raise HTTPException(status_code=400, detail="Email already registered")

    user = update_user(db, user, user_update)
    _cache_user(user)

    return user


def delete_user_account(db: Session, user_id: int) -> None:
    user = get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    delete_user(db, user)
    _cache_delete(f"user:{user_id}", f"refresh_token:{user_id}")


def logout_user_account(user_id: int) -> None:
    _cache_delete(f"refresh_token:{user_id}")


def get_user_info(db: Session, user_id: int) -> Optional[User]:
    return get_user_by_id(db, user_id)