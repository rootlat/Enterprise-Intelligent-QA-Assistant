import axios from 'axios'
import type { AxiosInstance, InternalAxiosRequestConfig, AxiosResponse } from 'axios'
import { useUserStore } from '@/stores/user'

const service: AxiosInstance = axios.create({
   baseURL: '/api',
   timeout: 60000,
})

service.interceptors.request.use(
   (config: InternalAxiosRequestConfig) => {
      const userStore = useUserStore()
      if (userStore.token) {
         config.headers.Authorization = `Bearer ${userStore.token}`
      }
      return config
   },
   (error) => {
      return Promise.reject(error)
   }
)

service.interceptors.response.use(
   (response: AxiosResponse) => {
      return response.data
   },
   async (error) => {
      const userStore = useUserStore()
      const originalRequest = error.config

      if (error.response?.status === 401 && !originalRequest._retry) {
         originalRequest._retry = true

         try {
            const refreshToken = userStore.refreshToken
            if (!refreshToken) {
               userStore.logout()
               return Promise.reject(error)
            }

            const response = (await service.post('/auth/refresh', { refresh_token: refreshToken })) as unknown as {
               access_token: string
               refresh_token: string
            }

            const { access_token, refresh_token } = response
            userStore.setToken(access_token, refresh_token)

            originalRequest.headers = originalRequest.headers || {}
            originalRequest.headers.Authorization = `Bearer ${access_token}`

            return service(originalRequest)
         } catch {
            userStore.logout()
            return Promise.reject(error)
         }
      }

      return Promise.reject(error)
   }
)

export default service
