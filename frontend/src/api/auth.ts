import service from '@/utils/axios'
import type { Token, User } from '@/stores/user'

export interface UserCreate {
   username: string
   email: string
   password: string
   full_name?: string
}

export interface UserUpdate {
   full_name?: string
   email?: string
}

export interface MessageResponse {
   message: string
}

export async function login(username: string, password: string): Promise<Token> {
   const formData = new URLSearchParams()
   formData.append('username', username)
   formData.append('password', password)

   return service.post('/auth/login', formData, {
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
   })
}

export async function register(user: UserCreate): Promise<User> {
   return service.post('/auth/register', user)
}

export async function refresh(refreshToken: string): Promise<Token> {
   return service.post('/auth/refresh', { refresh_token: refreshToken })
}

export async function logout(): Promise<MessageResponse> {
   return service.post('/auth/logout')
}

export async function getCurrentUser(): Promise<User> {
   return service.get('/auth/me')
}

export async function updateCurrentUser(user: UserUpdate): Promise<User> {
   return service.put('/auth/me', user)
}

export async function deleteCurrentUser(): Promise<MessageResponse> {
   return service.delete('/auth/me')
}

export async function getUserById(userId: number): Promise<User> {
   return service.get(`/auth/users/${userId}`)
}
