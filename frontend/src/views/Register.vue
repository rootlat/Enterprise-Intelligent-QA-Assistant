<script setup lang="ts">import { ref } from 'vue';
import { useRouter } from 'vue-router';
import { register } from '@/api/auth';
import { ElMessage } from 'element-plus';
import { User, Mail, Lock, UserPlus } from 'lucide-vue-next';
const router = useRouter();
const username = ref('');
const email = ref('');
const password = ref('');
const fullName = ref('');
const loading = ref(false);
async function handleRegister() {
   if (!username.value.trim()) {
      ElMessage.warning('请输入用户名');
      return;
   }
   if (!email.value.trim()) {
      ElMessage.warning('请输入邮箱');
      return;
   }
   if (!password.value.trim()) {
      ElMessage.warning('请输入密码');
      return;
   }
   loading.value = true;
   try {
      await register({
         username: username.value.trim(),
         email: email.value.trim(),
         password: password.value.trim(),
         full_name: fullName.value.trim() || undefined,
      });
      ElMessage.success('注册成功，请登录');
      router.push('/login');
   }
   catch (error: any) {
      const errorMsg = error.response?.data?.error || error.response?.data?.detail || error.response?.data?.message || '注册失败';
      ElMessage.error(errorMsg);
   }
   finally {
      loading.value = false;
   }
}
function goToLogin() {
   router.push('/login');
}
</script>

<template>
   <div class="register-container">
      <div class="register-card">
         <div class="register-header">
            <div class="logo-wrapper">
               <div class="logo-icon">
                  <UserPlus :size="40" />
               </div>
            </div>
            <h1>企业智能问答助手</h1>
            <p>创建新账户</p>
         </div>

         <div class="register-form">
            <div class="form-item">
               <div class="input-wrapper">
                  <User :size="20" class="input-icon" />
                  <input v-model="username" type="text" placeholder="用户名" class="form-input"
                     @keyup.enter="handleRegister" />
               </div>
            </div>

            <div class="form-item">
               <div class="input-wrapper">
                  <Mail :size="20" class="input-icon" />
                  <input v-model="email" type="email" placeholder="邮箱地址" class="form-input"
                     @keyup.enter="handleRegister" />
               </div>
            </div>

            <div class="form-item">
               <div class="input-wrapper">
                  <User :size="20" class="input-icon" />
                  <input v-model="fullName" type="text" placeholder="姓名（可选）" class="form-input"
                     @keyup.enter="handleRegister" />
               </div>
            </div>

            <div class="form-item">
               <div class="input-wrapper">
                  <Lock :size="20" class="input-icon" />
                  <input v-model="password" type="password" placeholder="密码" class="form-input"
                     @keyup.enter="handleRegister" />
               </div>
            </div>

            <button class="register-btn" :disabled="loading" @click="handleRegister">
               <UserPlus :size="18" />
               <span>{{ loading ? '注册中...' : '注 册' }}</span>
            </button>

            <div class="login-link">
               <span>已有账户？</span>
               <a href="javascript:void(0)" @click="goToLogin">立即登录</a>
            </div>
         </div>
      </div>
   </div>
</template>

<style scoped>
.register-container {
   min-height: 100vh;
   display: flex;
   align-items: center;
   justify-content: center;
   background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
   padding: 20px;
}

.register-card {
   background: white;
   border-radius: 16px;
   padding: 40px;
   width: 100%;
   max-width: 420px;
   box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
}

.register-header {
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

.register-header h1 {
   font-size: 24px;
   font-weight: 600;
   color: #333;
   margin: 0 0 8px 0;
}

.register-header p {
   font-size: 14px;
   color: #999;
   margin: 0;
}

.register-form {
   display: flex;
   flex-direction: column;
   gap: 16px;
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

.register-btn {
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
   margin-top: 8px;
}

.register-btn:hover:not(:disabled) {
   transform: translateY(-2px);
   box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
}

.register-btn:disabled {
   opacity: 0.7;
   cursor: not-allowed;
}

.login-link {
   text-align: center;
   font-size: 14px;
   color: #666;
   margin-top: 8px;
}

.login-link a {
   color: #667eea;
   text-decoration: none;
   font-weight: 500;
}

.login-link a:hover {
   text-decoration: underline;
}
</style>
