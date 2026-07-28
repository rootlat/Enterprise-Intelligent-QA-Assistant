import { defineStore } from 'pinia'
import { ref, computed } from 'vue'

export interface User {
   id: number
   username: string
   email: string
   full_name?: string
   is_active: boolean
   role: string
   created_at: string
   updated_at: string
}

export interface Token {
   access_token: string
   refresh_token: string
   token_type: string
}

const STORAGE_KEY_TOKEN = 'enterprise_qna_token'
const STORAGE_KEY_USER = 'enterprise_qna_user'

export const useUserStore = defineStore('user', () => {
   const token = ref<string>('')
   const refreshToken = ref<string>('')
   const user = ref<User | null>(null)

   const isLoggedIn = computed(() => !!token.value && !!user.value)
   const isAdmin = computed(() => user.value?.role === 'admin')

   function setToken(accessToken: string, refreshTokenValue: string) {
      token.value = accessToken
      refreshToken.value = refreshTokenValue
      localStorage.setItem(STORAGE_KEY_TOKEN, JSON.stringify({ access_token: accessToken, refresh_token: refreshTokenValue }))
   }

   function setUser(userData: User) {
      user.value = userData
      localStorage.setItem(STORAGE_KEY_USER, JSON.stringify(userData))
   }

   function logout() {
      token.value = ''
      refreshToken.value = ''
      user.value = null
      localStorage.removeItem(STORAGE_KEY_TOKEN)
      localStorage.removeItem(STORAGE_KEY_USER)
   }

   function loadFromStorage() {
      try {
         const tokenData = localStorage.getItem(STORAGE_KEY_TOKEN)
         if (tokenData) {
            const parsed = JSON.parse(tokenData)
            token.value = parsed.access_token || ''
            refreshToken.value = parsed.refresh_token || ''
         }

         const userData = localStorage.getItem(STORAGE_KEY_USER)
         if (userData) {
            user.value = JSON.parse(userData)
         }
      } catch {
         logout()
      }
   }

   return {
      token,
      refreshToken,
      user,
      isLoggedIn,
      isAdmin,
      setToken,
      setUser,
      logout,
      loadFromStorage,
   }
})
