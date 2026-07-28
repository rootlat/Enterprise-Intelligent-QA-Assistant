<script setup lang="ts">import { ref, computed } from 'vue';
import { useRouter } from 'vue-router';
import { useUserStore } from '@/stores/user';
import { updateCurrentUser, deleteCurrentUser, logout } from '@/api/auth';
import { ElMessage, ElMessageBox } from 'element-plus';
import { User, Mail, UserCircle, LogOut, Save, Trash2, ArrowLeft, Edit as EditIcon } from 'lucide-vue-next';
const router = useRouter();
const userStore = useUserStore();
const editing = ref(false);
const loading = ref(false);
const formData = ref({
   full_name: '',
   email: '',
});
const originalData = computed(() => ({
   full_name: userStore.user?.full_name || '',
   email: userStore.user?.email || '',
}));
function startEdit() {
   formData.value = { ...originalData.value };
   editing.value = true;
}
async function saveProfile() {
   loading.value = true;
   try {
      const updated = await updateCurrentUser({
         full_name: formData.value.full_name || undefined,
         email: formData.value.email || undefined,
      });
      userStore.setUser(updated);
      editing.value = false;
      ElMessage.success('个人信息更新成功');
   }
   catch (error: any) {
      const errorMsg = error.response?.data?.error || error.response?.data?.detail || error.response?.data?.message || '更新失败';
      ElMessage.error(errorMsg);
   }
   finally {
      loading.value = false;
   }
}
function cancelEdit() {
   editing.value = false;
}
async function handleDelete() {
   try {
      await ElMessageBox.confirm('确定要删除您的账户吗？此操作无法撤销。', '警告', {
         confirmButtonText: '确定删除',
         cancelButtonText: '取消',
         type: 'warning',
      });
      await deleteCurrentUser();
      userStore.logout();
      ElMessage.success('账户已删除');
      router.push('/login');
   }
   catch {
   }
}
async function handleLogout() {
   try {
      await logout();
      userStore.logout();
      ElMessage.success('退出登录成功');
      router.push('/login');
   }
   catch (error: any) {
      userStore.logout();
      router.push('/login');
   }
}
function goBack() {
   router.push('/chat');
}
</script>

<template>
   <div class="profile-layout">
      <header class="profile-header">
         <div class="header-content">
            <button class="back-btn" @click="goBack">
               <ArrowLeft :size="20" />
               <span>返回</span>
            </button>
            <h1>个人中心</h1>
            <button class="logout-btn" @click="handleLogout">
               <LogOut :size="18" />
               <span>退出登录</span>
            </button>
         </div>
      </header>

      <div class="profile-content">
         <div class="profile-card">
            <div class="avatar-section">
               <div class="avatar">
                  <UserCircle :size="64" />
               </div>
               <div class="user-basic">
                  <h2>{{ userStore.user?.full_name || userStore.user?.username }}</h2>
                  <p>用户名: {{ userStore.user?.username }}</p>
                  <p class="role-badge" :class="{ admin: userStore.isAdmin }">
                     {{ userStore.isAdmin ? '管理员' : '普通用户' }}
                  </p>
               </div>
            </div>

            <div class="info-section">
               <h3>基本信息</h3>

               <div class="form-group">
                  <label class="form-label">
                     <Mail :size="16" />
                     <span>邮箱</span>
                  </label>
                  <div v-if="!editing" class="form-value">{{ userStore.user?.email }}</div>
                  <input v-else v-model="formData.email" type="email" class="form-input" placeholder="请输入邮箱" />
               </div>

               <div class="form-group">
                  <label class="form-label">
                     <User :size="16" />
                     <span>姓名</span>
                  </label>
                  <div v-if="!editing" class="form-value">{{ userStore.user?.full_name || '-' }}</div>
                  <input v-else v-model="formData.full_name" type="text" class="form-input" placeholder="请输入姓名" />
               </div>

               <div class="form-group">
                  <label class="form-label">
                     <User :size="16" />
                     <span>创建时间</span>
                  </label>
                  <div class="form-value">{{ userStore.user?.created_at || '-' }}</div>
               </div>

               <div class="form-group">
                  <label class="form-label">
                     <User :size="16" />
                     <span>状态</span>
                  </label>
                  <div class="form-value">
                     <span class="status-badge" :class="{ active: userStore.user?.is_active }">
                        {{ userStore.user?.is_active ? '活跃' : '已禁用' }}
                     </span>
                  </div>
               </div>

               <div class="action-buttons">
                  <button v-if="!editing" class="edit-btn" @click="startEdit">
                     <EditIcon :size="16" />
                     <span>编辑信息</span>
                  </button>
                  <template v-else>
                     <button class="save-btn" :disabled="loading" @click="saveProfile">
                        <Save :size="16" />
                        <span>{{ loading ? '保存中...' : '保存' }}</span>
                     </button>
                     <button class="cancel-btn" @click="cancelEdit">
                        <span>取消</span>
                     </button>
                  </template>
               </div>

               <div class="danger-section">
                  <button class="delete-btn" @click="handleDelete">
                     <Trash2 :size="16" />
                     <span>删除账户</span>
                  </button>
               </div>
            </div>
         </div>
      </div>
   </div>
</template>

<style scoped>
.profile-layout {
   min-height: 100vh;
   background: #f5f7fa;
}

.profile-header {
   background: white;
   padding: 16px 24px;
   border-bottom: 1px solid #e8e8e8;
   box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
}

.header-content {
   max-width: 800px;
   margin: 0 auto;
   display: flex;
   align-items: center;
   justify-content: space-between;
}

.back-btn {
   display: flex;
   align-items: center;
   gap: 8px;
   padding: 8px 16px;
   background: transparent;
   border: 1px solid #e8e8e8;
   border-radius: 8px;
   color: #666;
   cursor: pointer;
   font-size: 14px;
   transition: all 0.3s ease;
}

.back-btn:hover {
   background: #f5f7fa;
   color: #333;
}

.header-content h1 {
   font-size: 18px;
   font-weight: 600;
   color: #333;
   margin: 0;
}

.logout-btn {
   display: flex;
   align-items: center;
   gap: 8px;
   padding: 8px 16px;
   background: #fff0f0;
   border: 1px solid #ffccc7;
   border-radius: 8px;
   color: #ff4d4f;
   cursor: pointer;
   font-size: 14px;
   transition: all 0.3s ease;
}

.logout-btn:hover {
   background: #fff2f0;
}

.profile-content {
   max-width: 800px;
   margin: 0 auto;
   padding: 24px;
}

.profile-card {
   background: white;
   border-radius: 16px;
   padding: 24px;
   box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
}

.avatar-section {
   display: flex;
   align-items: center;
   gap: 20px;
   padding-bottom: 20px;
   border-bottom: 1px solid #f0f0f0;
   margin-bottom: 20px;
}

.avatar {
   width: 100px;
   height: 100px;
   background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
   border-radius: 50%;
   display: flex;
   align-items: center;
   justify-content: center;
   color: white;
}

.user-basic h2 {
   font-size: 20px;
   font-weight: 600;
   color: #333;
   margin: 0 0 8px 0;
}

.user-basic p {
   font-size: 14px;
   color: #666;
   margin: 0 0 8px 0;
}

.role-badge {
   display: inline-block;
   padding: 4px 12px;
   background: #f5f7fa;
   color: #666;
   border-radius: 20px;
   font-size: 12px;
}

.role-badge.admin {
   background: #fff7e6;
   color: #fa8c16;
}

.info-section h3 {
   font-size: 16px;
   font-weight: 600;
   color: #333;
   margin: 0 0 20px 0;
}

.form-group {
   margin-bottom: 20px;
}

.form-label {
   display: flex;
   align-items: center;
   gap: 8px;
   font-size: 14px;
   font-weight: 500;
   color: #333;
   margin-bottom: 8px;
}

.form-value {
   font-size: 14px;
   color: #666;
   padding: 12px 16px;
   background: #f5f7fa;
   border-radius: 8px;
}

.form-input {
   width: 100%;
   padding: 12px 16px;
   border: 1px solid #e8e8e8;
   border-radius: 8px;
   font-size: 14px;
   outline: none;
   transition: all 0.3s ease;
}

.form-input:focus {
   border-color: #667eea;
   box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
}

.status-badge {
   display: inline-block;
   padding: 4px 12px;
   background: #fff0f0;
   color: #ff4d4f;
   border-radius: 20px;
   font-size: 12px;
}

.status-badge.active {
   background: #f6ffed;
   color: #52c41a;
}

.action-buttons {
   display: flex;
   gap: 12px;
   padding-bottom: 20px;
   border-bottom: 1px solid #f0f0f0;
}

.edit-btn,
.save-btn,
.cancel-btn {
   display: flex;
   align-items: center;
   gap: 8px;
   padding: 10px 20px;
   border-radius: 8px;
   font-size: 14px;
   font-weight: 500;
   cursor: pointer;
   transition: all 0.3s ease;
}

.edit-btn {
   background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
   color: white;
   border: none;
}

.edit-btn:hover {
   transform: translateY(-2px);
   box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
}

.save-btn {
   background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
   color: white;
   border: none;
}

.save-btn:hover:not(:disabled) {
   transform: translateY(-2px);
   box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
}

.save-btn:disabled {
   opacity: 0.7;
   cursor: not-allowed;
}

.cancel-btn {
   background: #f5f7fa;
   color: #666;
   border: 1px solid #e8e8e8;
}

.cancel-btn:hover {
   background: #e8e8e8;
}

.danger-section {
   margin-top: 20px;
}

.delete-btn {
   display: flex;
   align-items: center;
   gap: 8px;
   padding: 10px 20px;
   background: #fff0f0;
   color: #ff4d4f;
   border: 1px solid #ffccc7;
   border-radius: 8px;
   font-size: 14px;
   font-weight: 500;
   cursor: pointer;
   transition: all 0.3s ease;
   width: 100%;
   justify-content: center;
}

.delete-btn:hover {
   background: #fff2f0;
}
</style>
