<script setup lang="ts">import { ref } from 'vue';
import { useRouter } from 'vue-router';
import { useUserStore } from '@/stores/user';
import { login, getCurrentUser } from '@/api/auth';
import { ElMessage } from 'element-plus';
import { User, Lock, LogIn } from 'lucide-vue-next';
const router = useRouter();
const userStore = useUserStore();
const username = ref('');
const password = ref('');
const loading = ref(false);
async function handleLogin() {
   if (!username.value.trim() || !password.value.trim()) {
      ElMessage.warning('请输入用户名和密码');
      return;
   }
   loading.value = true;
   try {
      const token = await login(username.value.trim(), password.value.trim());
      userStore.setToken(token.access_token, token.refresh_token);
      const user = await getCurrentUser();
      userStore.setUser(user);
      ElMessage.success('登录成功');
      const redirect = router.currentRoute.value.query.redirect as string || '/chat';
      router.push(redirect);
   }
   catch (error: any) {
      userStore.logout();
      const errorMsg = error.response?.data?.error || error.response?.data?.detail || error.response?.data?.message || '登录失败，请检查用户名和密码';
      ElMessage.error(errorMsg);
   }
   finally {
      loading.value = false;
   }
}
function goToRegister() {
   router.push('/register');
}
</script>

<template>
   <div class="login-container">
      <div class="login-card">
         <div class="login-header">
            <div class="logo-wrapper">
               <div class="logo-icon">
                  <User :size="40" />
               </div>
            </div>
            <h1>企业智能问答助手</h1>
            <p>登录您的账户</p>
         </div>

         <div class="login-form">
            <div class="form-item">
               <div class="input-wrapper">
                  <User :size="20" class="input-icon" />
                  <input v-model="username" type="text" placeholder="用户名" class="form-input"
                     @keyup.enter="handleLogin" />
               </div>
            </div>

            <div class="form-item">
               <div class="input-wrapper">
                  <Lock :size="20" class="input-icon" />
                  <input v-model="password" type="password" placeholder="密码" class="form-input"
                     @keyup.enter="handleLogin" />
               </div>
            </div>

            <button class="login-btn" :disabled="loading" @click="handleLogin">
               <LogIn :size="18" />
               <span>{{ loading ? '登录中...' : '登 录' }}</span>
            </button>

            <div class="register-link">
               <span>还没有账户？</span>
               <a href="javascript:void(0)" @click="goToRegister">立即注册</a>
            </div>
         </div>
      </div>
   </div>
</template>

<style scoped>
.login-container {
   min-height: 100vh;
   display: flex;
   align-items: center;
   justify-content: center;
   background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
   padding: 20px;
}

.login-card {
   background: white;
   border-radius: 16px;
   padding: 40px;
   width: 100%;
   max-width: 420px;
   box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
}

.login-header {
   text-align: center;
   margin-bottom: 32px;
}

.logo-wrapper {
   margin-bottom: 16px;
}

.logo-icon {
   width: 80px;
   height: 80px;
   margin: 0 auto;
   background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
   border-radius: 50%;
   display: flex;
   align-items: center;
   justify-content: center;
   color: white;
}

.login-header h1 {
   font-size: 24px;
   font-weight: 600;
   color: #333;
   margin: 0 0 8px 0;
}

.login-header p {
   font-size: 14px;
   color: #999;
   margin: 0;
}

.login-form {
   display: flex;
   flex-direction: column;
   gap: 20px;
}

.form-item {
   width: 100%;
}

.input-wrapper {
   display: flex;
   align-items: center;
   border: 1px solid #e0e0e0;
   border-radius: 8px;
   padding: 0 16px;
   transition: all 0.3s ease;
}

.input-wrapper:focus-within {
   border-color: #667eea;
   box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
}

.input-icon {
   color: #999;
   margin-right: 12px;
}

.form-input {
   flex: 1;
   border: none;
   outline: none;
   padding: 14px 0;
   font-size: 14px;
   color: #333;
   background: transparent;
}

.form-input::placeholder {
   color: #ccc;
}

.login-btn {
   width: 100%;
   display: flex;
   align-items: center;
   justify-content: center;
   gap: 8px;
   padding: 14px;
   background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
   color: white;
   border: none;
   border-radius: 8px;
   font-size: 16px;
   font-weight: 500;
   cursor: pointer;
   transition: all 0.3s ease;
}

.login-btn:hover:not(:disabled) {
   transform: translateY(-2px);
   box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
}

.login-btn:disabled {
   opacity: 0.7;
   cursor: not-allowed;
}

.register-link {
   text-align: center;
   font-size: 14px;
   color: #666;
}

.register-link a {
   color: #667eea;
   text-decoration: none;
   font-weight: 500;
}

.register-link a:hover {
   text-decoration: underline;
}
</style>
