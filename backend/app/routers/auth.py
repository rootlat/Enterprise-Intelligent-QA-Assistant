from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.dependencies.auth import get_current_user, get_current_admin_user
from app.models.response import Token, RefreshTokenRequest, UserResponse, MessageResponse
from app.models.user import User, UserCreate, UserUpdate
from app.services.auth_service import (
    login_user,
    refresh_user_token,
    register_user,
    update_user_info,
    delete_user_account,
    logout_user_account,
    get_user_info
)

router = APIRouter(prefix="/api/auth", tags=["Auth"])


@router.post("/register", response_model=UserResponse, status_code=201)
def register(user_create: UserCreate, db: Session = Depends(get_db)):
    user = register_user(db, user_create)
    return UserResponse.model_validate(user)


@router.post("/login", response_model=Token)
def login(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db)
):
    return login_user(db, form_data.username, form_data.password)


@router.post("/refresh", response_model=Token)
def refresh(request: RefreshTokenRequest, db: Session = Depends(get_db)):
    return refresh_user_token(db, request.refresh_token)


@router.post("/logout", response_model=MessageResponse)
def logout(current_user: User = Depends(get_current_user)):
    logout_user_account(current_user.id)
    return {"message": "Successfully logged out"}


@router.get("/me", response_model=UserResponse)
def read_users_me(current_user: User = Depends(get_current_user)):
    return UserResponse.model_validate(current_user)


@router.put("/me", response_model=UserResponse)
def update_users_me(
    user_update: UserUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    user = update_user_info(db, current_user.id, user_update)
    return UserResponse.model_validate(user)


@router.delete("/me", response_model=MessageResponse)
def delete_users_me(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    delete_user_account(db, current_user.id)
    return {"message": "User deleted successfully"}


@router.get("/users/{user_id}", response_model=UserResponse)
def get_user(
    user_id: int,
    db: Session = Depends(get_db),
    current_admin: User = Depends(get_current_admin_user)
):
    user = get_user_info(db, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return UserResponse.model_validate(user)
