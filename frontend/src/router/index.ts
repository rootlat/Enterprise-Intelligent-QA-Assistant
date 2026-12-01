import { createRouter, createWebHistory, type RouteRecordRaw } from 'vue-router'
import { useUserStore } from '@/stores/user'

const routes: RouteRecordRaw[] = [
   {
      path: '/',
      name: 'Home',
      redirect: '/chat',
   },
   {
      path: '/login',
      name: 'Login',
      component: () => import('@/views/Login.vue'),
      meta: { requiresAuth: false },
   },
   {
      path: '/register',
      name: 'Register',
      component: () => import('@/views/Register.vue'),
      meta: { requiresAuth: false },
   },
   {
      path: '/chat',
      name: 'Chat',
      component: () => import('@/views/Chat.vue'),
      meta: { requiresAuth: true },
   },
   {
      path: '/profile',
      name: 'Profile',
      component: () => import('@/views/Profile.vue'),
      meta: { requiresAuth: true },
   },
   {
      path: '/upload',
      name: 'Upload',
      component: () => import('@/views/Upload.vue'),
      meta: { requiresAuth: true, requiresAdmin: true },
   },
]

const router = createRouter({
   history: createWebHistory(),
   routes,
})

router.beforeEach((to, _from, next) => {
   const userStore = useUserStore()

   if (to.meta.requiresAuth && !userStore.isLoggedIn) {
      next({ name: 'Login', query: { redirect: to.fullPath } })
   } else if ((to.name === 'Login' || to.name === 'Register') && userStore.isLoggedIn) {
      next({ name: 'Chat' })
   } else if (to.meta.requiresAdmin && !userStore.isAdmin) {
      // 非管理员禁止访问需要管理员权限的页面
      next({ name: 'Chat' })
   } else {
      next()
   }
})

export default router
