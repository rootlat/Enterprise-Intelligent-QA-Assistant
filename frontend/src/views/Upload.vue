<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { useUserStore } from '@/stores/user'
import {
   uploadDocuments,
   listDocuments,
   deleteDocument,
   importDefaultDocuments,
   getDocumentCategories,
   createCategory,
   deleteCategory,
   updateDocumentCategory,
   type UploadResult,
   type Document,
   type DocumentsStats,
   type DocumentsResponse,
   type Category
} from '@/api/qa'
import { ElMessage, ElUpload, ElPagination, ElTable, ElTableColumn, ElCheckbox, ElMessageBox, ElSelect, ElOption, ElTag } from 'element-plus'
import { ArrowLeft, Upload, FileText, Clock, CheckCircle, XCircle, AlertCircle, Trash2, RefreshCw, Database, FolderTree, Plus } from 'lucide-vue-next'

const router = useRouter()
const userStore = useUserStore()
const uploading = ref(false)
const uploadProgress = ref(0)
const uploadStatusText = ref('')
const uploadResults = ref<UploadResult[]>([])
const documents = ref<Document[]>([])
const stats = ref<DocumentsStats | null>(null)
const loadingDocuments = ref(false)
const loadingImport = ref(false)
const searchQuery = ref('')

// 分类相关
const categories = ref<Category[]>([])
const loadingCategories = ref(false)
const selectedCategoryId = ref<number | null>(null) // 上传时选择的分类
const filterCategoryId = ref<number | null>(null)   // 列表筛选分类
const filterStatus = ref<string>('')
const newCategoryName = ref('')
const newCategoryDesc = ref('')
const creatingCategory = ref(false)

// 待上传文件收集（多文件选择时 accumulate，防抖统一上传）
const pendingFiles = ref<File[]>([])
let uploadDebounceTimer: ReturnType<typeof setTimeout> | null = null

const pageSize = ref(10)
const currentPage = ref(1)
const isGlobal = ref(false)

// 操作中的文档ID集合，防止重复点击
const operatingDocIds = ref<Set<number>>(new Set())

const totalFiles = computed(() => documents.value.length)

const paginatedFiles = computed(() => {
   const start = (currentPage.value - 1) * pageSize.value
   const end = start + pageSize.value
   return documents.value.slice(start, end)
})

function formatTime(dateStr: string): string {
   return new Date(dateStr).toLocaleString('zh-CN')
}

function getStatusText(status: string): string {
   const statusMap: Record<string, string> = {
      uploaded: '已上传',
      indexing: '索引中',
      indexed: '已索引',
      failed: '失败',
   }
   return statusMap[status] || status
}

function getStatusClass(status: string): string {
   return status
}

async function loadCategories() {
   loadingCategories.value = true
   try {
      const response = await getDocumentCategories()
      if (response.code === 200) {
         categories.value = response.data.categories
      }
   } catch (error: any) {
      ElMessage.error(error.response?.data?.message || '加载分类失败')
   } finally {
      loadingCategories.value = false
   }
}

async function loadDocuments() {
   loadingDocuments.value = true
   try {
      const response = await listDocuments(
         filterStatus.value || undefined,
         undefined,
         filterCategoryId.value,
         undefined,
         searchQuery.value
      )
      if (response.code === 200) {
         documents.value = response.data.documents
         stats.value = response.data.stats
         currentPage.value = 1
      }
   } catch (error: any) {
      ElMessage.error(error.response?.data?.message || '加载文档列表失败')
   }
   loadingDocuments.value = false
}

async function handleCreateCategory() {
   const name = newCategoryName.value.trim()
   if (!name) {
      ElMessage.warning('请输入分类名称')
      return
   }
   creatingCategory.value = true
   try {
      const response = await createCategory(name, newCategoryDesc.value.trim() || undefined)
      if (response.code === 200) {
         ElMessage.success(`分类「${name}」创建成功`)
         newCategoryName.value = ''
         newCategoryDesc.value = ''
         await loadCategories()
      } else {
         ElMessage.error(response.message || '创建分类失败')
      }
   } catch (error: any) {
      ElMessage.error(error.response?.data?.message || '创建分类失败')
   } finally {
      creatingCategory.value = false
   }
}

async function handleDeleteCategory(category: Category) {
   if ((category.document_count ?? 0) > 0) {
      try {
         await ElMessageBox.confirm(
            `分类「${category.name}」下有 ${category.document_count} 个文档，删除后这些文档将变为「未分类」。是否继续？`,
            '确认删除分类',
            { confirmButtonText: '确定', cancelButtonText: '取消', type: 'warning' }
         )
      } catch {
         return
      }
   } else {
      try {
         await ElMessageBox.confirm(`确定删除分类「${category.name}」？`, '确认删除', {
            confirmButtonText: '确定', cancelButtonText: '取消', type: 'warning'
         })
      } catch {
         return
      }
   }

   try {
      const response = await deleteCategory(category.id, null)
      if (response.code === 200) {
         ElMessage.success('分类删除成功')
         await loadCategories()
         await loadDocuments()
      } else {
         ElMessage.error(response.message || '删除分类失败')
      }
   } catch (error: any) {
      ElMessage.error(error.response?.data?.message || '删除分类失败')
   }
}

/**
 * 文件选择回调：收集所有选中文件，防抖后统一上传。
 * ElUpload 的 on-change 每次只回调一个文件，多文件选择时会连续调用多次，
 * 因此需要 accumulate + debounce，确保多文件只发一次请求。
 */
function handleFileChange(file: any) {
   const raw = (file as any).raw
   if (raw && raw instanceof File) {
      pendingFiles.value.push(raw)
   }
   // 重置防抖定时器
   if (uploadDebounceTimer) clearTimeout(uploadDebounceTimer)
   uploadDebounceTimer = setTimeout(() => {
      if (pendingFiles.value.length > 0) {
         const filesToUpload = [...pendingFiles.value]
         pendingFiles.value = []
         handleFileUpload(filesToUpload)
      }
   }, 200)
}

async function handleFileUpload(files: File[]) {
   if (files.length === 0) return

   uploading.value = true
   uploadProgress.value = 10
   uploadStatusText.value = `正在准备上传 ${files.length} 个文件...`
   uploadResults.value = []

   try {
      uploadProgress.value = 30
      uploadStatusText.value = `正在上传 ${files.length} 个文件到服务器...`

      const response = await uploadDocuments(files, isGlobal.value, selectedCategoryId.value)

      uploadProgress.value = 70
      uploadStatusText.value = '正在索引文档...'

      if (response.code === 200) {
         uploadProgress.value = 100
         uploadStatusText.value = '上传完成'

         const summary = response.data.summary
         if (summary.uploaded > 0) {
            ElMessage.success(`成功上传 ${summary.uploaded} 个文件`)
         }
         if (summary.skipped > 0) {
            ElMessage.info(`${summary.skipped} 个文件已存在，已跳过`)
         }
         if (summary.failed > 0) {
            ElMessage.error(`${summary.failed} 个文件上传失败`)
         }

         await loadDocuments()
         await loadCategories()

         // 立即关闭上传状态，显示结果
         uploading.value = false
         uploadResults.value = response.data.results
      }
      else {
         ElMessage.error(response.message || '上传失败')
         uploading.value = false
         uploadProgress.value = 0
         uploadStatusText.value = ''
      }
   }
   catch (error: any) {
      ElMessage.error(error.response?.data?.error || '网络错误')
      uploading.value = false
      uploadProgress.value = 0
      uploadStatusText.value = ''
   }
}

async function handleImportDefaults() {
   if (!userStore.isAdmin) return

   try {
      loadingImport.value = true
      const response = await importDefaultDocuments()
      if (response.code === 200) {
         ElMessage.success('预设文档导入成功')
         await loadDocuments()
         await loadCategories()
      }
      else {
         ElMessage.error(response.message || '导入失败')
      }
   }
   catch (error: any) {
      ElMessage.error(error.response?.data?.error || '网络错误')
   }
   finally {
      loadingImport.value = false
   }
}

async function handleRemoveDocument(documentId: number, fileName: string) {
   try {
      await ElMessageBox.confirm(`确定删除文件「${fileName}」？此操作将同时删除向量索引和本地文件，不可恢复。`, '确认删除', {
         confirmButtonText: '确定',
         cancelButtonText: '取消',
         type: 'warning',
      })

      operatingDocIds.value.add(documentId)
      const response = await deleteDocument(documentId)
      if (response.code === 200) {
         ElMessage.success('删除成功')
         await loadDocuments()
         await loadCategories()
      }
      else {
         ElMessage.error(response.message || '删除失败')
      }
   }
   catch (error: any) {
      if (error !== 'cancel') {
         ElMessage.error(error.response?.data?.message || error.response?.data?.error || '删除失败')
      }
   }
   finally {
      operatingDocIds.value.delete(documentId)
   }
}

async function handleChangeCategory(doc: Document, newCategoryId: number | null) {
   if (doc.category_id === newCategoryId) return
   const docId = doc.id
   operatingDocIds.value.add(docId)
   try {
      const response = await updateDocumentCategory(docId, newCategoryId)
      if (response.code === 200) {
         doc.category_id = response.data.category_id
         doc.category_name = response.data.category_name
         ElMessage.success('分类已更新')
         await loadCategories()
      } else {
         ElMessage.error(response.message || '分类更新失败')
      }
   } catch (error: any) {
      ElMessage.error(error.response?.data?.message || '分类更新失败')
   } finally {
      operatingDocIds.value.delete(docId)
   }
}

function goBack() {
   router.push('/chat')
}

function handlePageChange(page: number) {
   currentPage.value = page
}

function handleSizeChange(size: number) {
   pageSize.value = size
   currentPage.value = 1
}

function handleFilterChange() {
   loadDocuments()
}

function resetFilters() {
   filterCategoryId.value = null
   filterStatus.value = ''
   searchQuery.value = ''
   loadDocuments()
}

// 搜索防抖
let searchTimer: ReturnType<typeof setTimeout> | null = null
function handleSearchInput() {
   if (searchTimer) clearTimeout(searchTimer)
   searchTimer = setTimeout(() => {
      loadDocuments()
   }, 350)
}

onMounted(() => {
   Promise.all([loadCategories(), loadDocuments()])
})
</script>

<template>
   <div class="upload-layout">
      <header class="upload-header">
         <div class="header-content">
            <button class="back-btn" @click="goBack">
               <ArrowLeft :size="20" />
               <span>返回</span>
            </button>
            <h1>知识管理</h1>
            <div></div>
         </div>
      </header>

      <div class="upload-content">
         <!-- 分类管理区（仅管理员可见） -->
         <div v-if="userStore.isAdmin" class="category-card">
            <div class="card-header">
               <h3 class="card-title">
                  <FolderTree :size="18" />
                  <span>分类管理</span>
               </h3>
            </div>

            <div class="category-create-row">
               <input
                  v-model="newCategoryName"
                  class="category-input"
                  placeholder="新分类名称"
                  maxlength="100"
                  @keyup.enter="handleCreateCategory"
               />
               <input
                  v-model="newCategoryDesc"
                  class="category-input desc"
                  placeholder="分类描述（可选）"
                  maxlength="255"
               />
               <button class="create-btn" @click="handleCreateCategory" :disabled="creatingCategory || !newCategoryName.trim()">
                  <Plus :size="16" />
                  <span>创建</span>
               </button>
            </div>

            <div v-if="categories.length === 0 && !loadingCategories" class="category-empty">
               暂无分类，上传文件时可留空表示未分类
            </div>

            <div v-else class="category-list">
               <div v-for="cat in categories" :key="cat.id" class="category-item">
                  <div class="category-info">
                     <span class="category-name">{{ cat.name }}</span>
                     <span class="category-count">{{ cat.document_count ?? 0 }} 个文档</span>
                     <span v-if="cat.description" class="category-desc">{{ cat.description }}</span>
                  </div>
                  <button class="category-delete-btn" @click="handleDeleteCategory(cat)" title="删除分类">
                     <Trash2 :size="14" />
                  </button>
               </div>
            </div>
         </div>

         <!-- 上传区（仅管理员可见） -->
         <div v-if="userStore.isAdmin" class="upload-card">
            <h3 class="card-title">上传文件</h3>
            <div class="upload-options">
               <label class="global-checkbox">
                  <ElCheckbox v-model="isGlobal" />
                  <span>设为全局文档（所有用户可见）</span>
               </label>
               <div class="category-select-row">
                  <span class="select-label">上传到分类：</span>
                  <ElSelect
                     v-model="selectedCategoryId"
                     placeholder="不选择则归为未分类"
                     clearable
                     :loading="loadingCategories"
                     style="width: 240px"
                  >
                     <ElOption
                        v-for="cat in categories"
                        :key="cat.id"
                        :label="cat.name"
                        :value="cat.id"
                     />
                  </ElSelect>
               </div>
            </div>
            <ElUpload
               class="upload-dragger"
               drag
               multiple
               :before-upload="() => false"
               :auto-upload="false"
               :on-change="handleFileChange"
               :on-remove="() => {}"
               :disabled="uploading"
            >
               <div class="upload-icon">
                  <Upload :size="48" />
               </div>
               <div class="upload-text">
                  <p>拖拽文件到此处上传</p>
                  <p class="upload-hint">或点击选择文件</p>
               </div>
               <div class="upload-tips">
                  <span>支持格式：txt、md、pdf、docx、doc</span>
               </div>
            </ElUpload>

            <!-- 上传进度条 -->
            <div v-if="uploading" class="upload-progress-overlay">
               <div class="progress-container">
                  <div class="progress-spinner" :class="{ 'done': uploadProgress >= 100 }"></div>
                  <div class="progress-info">
                     <div class="progress-text">{{ uploadStatusText }}</div>
                     <div class="progress-bar-wrapper">
                        <div class="progress-bar-fill" :style="{ width: uploadProgress + '%' }"></div>
                     </div>
                     <div class="progress-percent">{{ uploadProgress }}%</div>
                  </div>
               </div>
            </div>

            <div v-if="uploadResults.length > 0 && !uploading" class="upload-results">
               <h4 class="results-title">上传结果</h4>
               <div v-for="(result, index) in uploadResults" :key="index" class="result-item" :class="result.status">
                  <CheckCircle v-if="result.status === 'success'" :size="16" />
                  <XCircle v-else-if="result.status === 'failed' || result.status === 'error'" :size="16" />
                  <AlertCircle v-else-if="result.status === 'skipped'" :size="16" />
                  <span class="result-name">{{ result.file_name }}</span>
                  <span class="result-message">{{ result.message }}</span>
                  <span v-if="result.file_size" class="result-size">{{ result.file_size }}</span>
                  <span v-if="result.index_count" class="result-count">{{ result.index_count }} 个节点</span>
               </div>
            </div>
         </div>

         <!-- 文档列表 -->
         <div class="file-list-card">
            <div class="card-header">
               <h3 class="card-title">
                  <Database :size="18" />
                  <span>文档列表</span>
               </h3>
               <div class="card-actions">
                  <button
                     v-if="userStore.isAdmin"
                     class="import-btn"
                     @click="handleImportDefaults"
                     :disabled="loadingImport"
                  >
                     <RefreshCw :size="16" :class="{ spinning: loadingImport }" />
                     <span>导入预设文档</span>
                  </button>
                  <button class="refresh-btn" @click="loadDocuments" :disabled="loadingDocuments">
                     <RefreshCw :size="16" :class="{ spinning: loadingDocuments }" />
                     <span>刷新</span>
                  </button>
               </div>
            </div>

            <!-- 筛选条 -->
            <div class="filter-bar">
               <div class="filter-item search-item">
                  <span class="filter-label">搜索：</span>
                  <input
                     v-model="searchQuery"
                     class="search-input"
                     placeholder="按文件名模糊搜索..."
                     @input="handleSearchInput"
                     @keyup.enter="loadDocuments"
                  />
               </div>
               <div class="filter-item">
                  <span class="filter-label">分类：</span>
                  <ElSelect
                     v-model="filterCategoryId"
                     placeholder="全部分类"
                     clearable
                     :loading="loadingCategories"
                     style="width: 180px"
                     @change="handleFilterChange"
                  >
                     <ElOption label="未分类" :value="0" />
                     <ElOption
                        v-for="cat in categories"
                        :key="cat.id"
                        :label="cat.name"
                        :value="cat.id"
                     />
                  </ElSelect>
               </div>
               <div class="filter-item">
                  <span class="filter-label">状态：</span>
                  <ElSelect v-model="filterStatus" placeholder="全部状态" clearable style="width: 140px" @change="handleFilterChange">
                     <ElOption label="已上传" value="uploaded" />
                     <ElOption label="索引中" value="indexing" />
                     <ElOption label="已索引" value="indexed" />
                     <ElOption label="失败" value="failed" />
                  </ElSelect>
               </div>
               <button class="reset-btn" @click="resetFilters">重置</button>
            </div>

            <div v-if="stats" class="stats-bar">
               <span class="stat-item">
                  <span class="stat-label">总计</span>
                  <span class="stat-value">{{ stats.total }}</span>
               </span>
               <span class="stat-item">
                  <span class="stat-label">已上传</span>
                  <span class="stat-value uploaded">{{ stats.uploaded }}</span>
               </span>
               <span class="stat-item">
                  <span class="stat-label">索引中</span>
                  <span class="stat-value indexing">{{ stats.indexing }}</span>
               </span>
               <span class="stat-item">
                  <span class="stat-label">已索引</span>
                  <span class="stat-value indexed">{{ stats.indexed }}</span>
               </span>
               <span class="stat-item">
                  <span class="stat-label">失败</span>
                  <span class="stat-value failed">{{ stats.failed }}</span>
               </span>
            </div>

            <div v-if="documents.length === 0" class="empty-state">
               <FileText :size="48" />
               <p>暂无文档</p>
               <p class="empty-hint">点击上方按钮上传文件或导入预设文档</p>
            </div>

            <div v-else>
               <ElTable :data="paginatedFiles" border stripe class="file-table">
                  <ElTableColumn prop="file_name" label="文件名" min-width="200">
                     <template #default="scope">
                        <div class="file-name-cell">
                           <FileText :size="16" />
                           <span>{{ scope.row.file_name }}</span>
                           <span v-if="scope.row.is_global" class="global-badge">全局</span>
                           <span v-if="scope.row.source_type === 'default'" class="default-badge">预设</span>
                        </div>
                     </template>
                  </ElTableColumn>
                  <ElTableColumn prop="file_size_formatted" label="文件大小" width="110" />
                  <ElTableColumn label="分类" min-width="160">
                     <template #default="scope">
                        <ElSelect
                           v-if="userStore.isAdmin"
                           :model-value="scope.row.category_id"
                           placeholder="未分类"
                           clearable
                           size="small"
                           style="width: 100%"
                           :loading="loadingCategories"
                           @change="(val: any) => handleChangeCategory(scope.row, val === '' || val === undefined ? null : val)"
                        >
                           <ElOption
                              v-for="cat in categories"
                              :key="cat.id"
                              :label="cat.name"
                              :value="cat.id"
                           />
                        </ElSelect>
                        <ElTag v-else-if="scope.row.category_name" size="small" type="info">
                           {{ scope.row.category_name }}
                        </ElTag>
                        <span v-else class="no-category">未分类</span>
                     </template>
                  </ElTableColumn>
                  <ElTableColumn prop="index_count" label="索引节点" width="100">
                     <template #default="scope">
                        {{ scope.row.index_count || '-' }}
                     </template>
                  </ElTableColumn>
                  <ElTableColumn prop="status" label="状态" width="100">
                     <template #default="scope">
                        <span class="status-badge" :class="getStatusClass(scope.row.status)">
                           {{ getStatusText(scope.row.status) }}
                        </span>
                     </template>
                  </ElTableColumn>
                  <ElTableColumn prop="created_at" label="上传时间" width="170">
                     <template #default="scope">
                        <div class="time-cell">
                           <Clock :size="14" />
                           <span>{{ formatTime(scope.row.created_at) }}</span>
                        </div>
                     </template>
                  </ElTableColumn>
                  <ElTableColumn label="操作" width="80">
                     <template #default="scope">
                        <button
                           class="remove-btn"
                           @click="handleRemoveDocument(scope.row.id, scope.row.file_name)"
                           :disabled="operatingDocIds.has(scope.row.id)"
                           title="删除"
                        >
                           <Trash2 :size="14" />
                        </button>
                     </template>
                  </ElTableColumn>
               </ElTable>

               <div class="pagination-wrapper">
                  <ElPagination
                     v-model:current-page="currentPage"
                     v-model:page-size="pageSize"
                     :page-sizes="[10, 20, 50]"
                     :total="totalFiles"
                     layout="total, sizes, prev, pager, next"
                     @size-change="handleSizeChange"
                     @current-change="handlePageChange"
                  />
               </div>
            </div>
         </div>
      </div>
   </div>
</template>

<style scoped>
.upload-layout {
   min-height: 100vh;
   background: #f5f7fa;
}

.upload-header {
   background: white;
   padding: 16px 24px;
   border-bottom: 1px solid #e8e8e8;
   box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
}

.header-content {
   max-width: 1200px;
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

.upload-content {
   max-width: 1200px;
   margin: 0 auto;
   padding: 24px;
   display: flex;
   flex-direction: column;
   gap: 24px;
}

.upload-card,
.file-list-card,
.category-card {
   background: white;
   border-radius: 16px;
   padding: 24px;
   box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
}

.card-header {
   display: flex;
   align-items: center;
   justify-content: space-between;
   margin-bottom: 20px;
}

.card-title {
   font-size: 16px;
   font-weight: 600;
   color: #333;
   margin: 0;
   display: flex;
   align-items: center;
   gap: 8px;
}

.card-actions {
   display: flex;
   align-items: center;
   gap: 8px;
}

.import-btn,
.refresh-btn,
.reset-btn {
   display: flex;
   align-items: center;
   gap: 6px;
   padding: 6px 12px;
   background: #f5f7fa;
   border: 1px solid #e8e8e8;
   border-radius: 6px;
   color: #666;
   cursor: pointer;
   font-size: 13px;
   transition: all 0.2s ease;
}

.import-btn:hover:not(:disabled),
.refresh-btn:hover:not(:disabled),
.reset-btn:hover {
   background: #e8e8e8;
}

.import-btn:disabled,
.refresh-btn:disabled {
   opacity: 0.5;
   cursor: not-allowed;
}

.refresh-btn .spinning,
.import-btn .spinning {
   animation: spin 1s linear infinite;
}

@keyframes spin {
   from { transform: rotate(0deg); }
   to { transform: rotate(360deg); }
}

/* 分类管理样式 */
.category-create-row {
   display: flex;
   gap: 8px;
   margin-bottom: 16px;
   flex-wrap: wrap;
}

.category-input {
   flex: 1;
   min-width: 160px;
   padding: 8px 12px;
   border: 1px solid #d9d9d9;
   border-radius: 6px;
   font-size: 14px;
   transition: border-color 0.2s;
}

.category-input:focus {
   outline: none;
   border-color: #667eea;
}

.category-input.desc {
   flex: 2;
}

.create-btn {
   display: flex;
   align-items: center;
   gap: 6px;
   padding: 8px 16px;
   background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
   color: white;
   border: none;
   border-radius: 6px;
   cursor: pointer;
   font-size: 13px;
   transition: opacity 0.2s;
}

.create-btn:hover:not(:disabled) {
   opacity: 0.9;
}

.create-btn:disabled {
   opacity: 0.5;
   cursor: not-allowed;
}

.category-empty {
   padding: 16px;
   text-align: center;
   color: #999;
   font-size: 13px;
   background: #fafafa;
   border-radius: 8px;
}

.category-list {
   display: flex;
   flex-direction: column;
   gap: 8px;
}

.category-item {
   display: flex;
   align-items: center;
   justify-content: space-between;
   padding: 10px 14px;
   background: #fafafa;
   border-radius: 8px;
   transition: background 0.2s;
}

.category-item:hover {
   background: #f0f2f5;
}

.category-info {
   display: flex;
   align-items: center;
   gap: 12px;
   flex: 1;
   flex-wrap: wrap;
}

.category-name {
   font-weight: 600;
   color: #333;
   font-size: 14px;
}

.category-count {
   font-size: 12px;
   color: #999;
   background: white;
   padding: 2px 8px;
   border-radius: 10px;
   border: 1px solid #e8e8e8;
}

.category-desc {
   font-size: 12px;
   color: #666;
}

.category-delete-btn {
   display: flex;
   align-items: center;
   justify-content: center;
   width: 28px;
   height: 28px;
   border: none;
   background: transparent;
   border-radius: 6px;
   cursor: pointer;
   color: #999;
   transition: all 0.2s ease;
}

.category-delete-btn:hover {
   background: #fff0f0;
   color: #ff4d4f;
}

/* 上传区样式 */
.upload-options {
   margin-bottom: 16px;
   display: flex;
   flex-direction: column;
   gap: 12px;
}

.global-checkbox {
   display: flex;
   align-items: center;
   gap: 8px;
   font-size: 14px;
   color: #666;
}

.global-checkbox :deep(.el-checkbox__label) {
   color: inherit;
}

.category-select-row {
   display: flex;
   align-items: center;
   gap: 8px;
   font-size: 14px;
   color: #666;
}

.select-label {
   white-space: nowrap;
}

.upload-dragger {
   width: 100%;
}

:deep(.el-upload-dragger) {
   width: 100%;
   height: 200px;
   border: 2px dashed #d9d9d9;
   border-radius: 12px;
   display: flex;
   flex-direction: column;
   align-items: center;
   justify-content: center;
   cursor: pointer;
   transition: all 0.3s ease;
   background: #fafafa;
}

:deep(.el-upload-dragger:hover) {
   border-color: #667eea;
   background: rgba(102, 126, 234, 0.05);
}

:deep(.el-upload-dragger.is-dragover) {
   border-color: #667eea;
   background: rgba(102, 126, 234, 0.1);
}

:deep(.el-upload-dragger.is-disabled) {
   opacity: 0.5;
   cursor: not-allowed;
}

.upload-icon {
   width: 80px;
   height: 80px;
   background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
   border-radius: 50%;
   display: flex;
   align-items: center;
   justify-content: center;
   color: white;
   margin-bottom: 16px;
}

.upload-text {
   text-align: center;
   margin-bottom: 8px;
}

.upload-text p {
   margin: 0;
   font-size: 16px;
   font-weight: 500;
   color: #333;
}

.upload-hint {
   font-size: 14px;
   color: #999 !important;
   font-weight: 400 !important;
}

.upload-tips {
   font-size: 12px;
   color: #999;
}

.upload-results {
   margin-top: 20px;
   padding-top: 20px;
   border-top: 1px solid #e8e8e8;
}

.results-title {
   font-size: 14px;
   font-weight: 600;
   color: #333;
   margin: 0 0 12px 0;
}

.result-item {
   display: flex;
   align-items: center;
   gap: 8px;
   padding: 8px 12px;
   border-radius: 8px;
   margin-bottom: 8px;
   font-size: 13px;
}

.result-item.success { background: #f6ffed; color: #52c41a; }
.result-item.failed,
.result-item.error { background: #fff2f0; color: #ff4d4f; }
.result-item.skipped { background: #fffbe6; color: #fa8c16; }

.result-name { flex: 1; }
.result-message { color: inherit; opacity: 0.8; }
.result-size,
.result-count { font-size: 12px; opacity: 0.7; }

/* 筛选条 */
.filter-bar {
   display: flex;
   align-items: center;
   gap: 16px;
   padding: 12px 16px;
   background: #fafafa;
   border-radius: 8px;
   margin-bottom: 16px;
   flex-wrap: wrap;
}

.filter-item {
   display: flex;
   align-items: center;
   gap: 6px;
   font-size: 13px;
   color: #666;
}

.filter-label {
   white-space: nowrap;
}

.search-item {
   flex: 1;
   min-width: 200px;
}

.search-input {
   flex: 1;
   padding: 6px 12px;
   border: 1px solid #d9d9d9;
   border-radius: 6px;
   font-size: 13px;
   transition: border-color 0.2s;
   outline: none;
}

.search-input:focus {
   border-color: #667eea;
   box-shadow: 0 0 0 2px rgba(102, 126, 234, 0.1);
}

/* 上传进度遮罩 */
.upload-progress-overlay {
   margin-top: 16px;
   padding: 24px;
   background: linear-gradient(135deg, rgba(102, 126, 234, 0.05) 0%, rgba(118, 75, 162, 0.05) 100%);
   border: 1px solid rgba(102, 126, 234, 0.2);
   border-radius: 12px;
}

.progress-container {
   display: flex;
   align-items: center;
   gap: 20px;
}

.progress-spinner {
   width: 36px;
   height: 36px;
   border: 3px solid rgba(102, 126, 234, 0.2);
   border-top-color: #667eea;
   border-radius: 50%;
   animation: spin 0.8s linear infinite;
   flex-shrink: 0;
}

.progress-spinner.done {
   animation: none;
   border-color: #52c41a;
   border-top-color: #52c41a;
}

.progress-info {
   flex: 1;
   display: flex;
   flex-direction: column;
   gap: 8px;
}

.progress-text {
   font-size: 14px;
   color: #333;
   font-weight: 500;
}

.progress-bar-wrapper {
   width: 100%;
   height: 8px;
   background: rgba(102, 126, 234, 0.15);
   border-radius: 4px;
   overflow: hidden;
}

.progress-bar-fill {
   height: 100%;
   background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
   border-radius: 4px;
   transition: width 0.4s ease;
}

.progress-percent {
   font-size: 12px;
   color: #999;
   text-align: right;
}

.stats-bar {
   display: flex;
   gap: 24px;
   padding: 16px;
   background: #fafafa;
   border-radius: 8px;
   margin-bottom: 20px;
   flex-wrap: wrap;
}

.stat-item {
   display: flex;
   flex-direction: column;
   gap: 4px;
}

.stat-label {
   font-size: 12px;
   color: #999;
}

.stat-value {
   font-size: 18px;
   font-weight: 600;
   color: #333;
}

.stat-value.uploaded { color: #1890ff; }
.stat-value.indexing { color: #fa8c16; }
.stat-value.indexed { color: #52c41a; }
.stat-value.failed { color: #ff4d4f; }

.empty-state {
   display: flex;
   flex-direction: column;
   align-items: center;
   justify-content: center;
   padding: 60px 20px;
   color: #999;
}

.empty-state FileText {
   margin-bottom: 16px;
   opacity: 0.5;
}

.empty-state p {
   margin: 0;
   font-size: 14px;
}

.empty-hint {
   margin-top: 8px;
   color: #999;
   font-size: 12px;
}

.file-table {
   width: 100%;
}

:deep(.el-table th) {
   background: #fafafa;
   font-weight: 600;
   color: #333;
}

.file-name-cell {
   display: flex;
   align-items: center;
   gap: 8px;
   color: #333;
}

.global-badge {
   padding: 2px 6px;
   background: #fffbe6;
   color: #fa8c16;
   border-radius: 4px;
   font-size: 11px;
   font-weight: 500;
}

.default-badge {
   padding: 2px 6px;
   background: #e6f7ff;
   color: #1890ff;
   border-radius: 4px;
   font-size: 11px;
   font-weight: 500;
}

.no-category {
   color: #bbb;
   font-size: 13px;
   font-style: italic;
}

.time-cell {
   display: flex;
   align-items: center;
   gap: 6px;
   color: #666;
   font-size: 13px;
}

.status-badge {
   display: inline-block;
   padding: 4px 12px;
   border-radius: 20px;
   font-size: 12px;
   font-weight: 500;
}

.status-badge.uploaded { background: #e6f7ff; color: #1890ff; }
.status-badge.indexing { background: #fffbe6; color: #fa8c16; }
.status-badge.indexed { background: #f6ffed; color: #52c41a; }
.status-badge.failed { background: #fff2f0; color: #ff4d4f; }

.remove-btn {
   display: flex;
   align-items: center;
   justify-content: center;
   width: 32px;
   height: 32px;
   border: none;
   background: transparent;
   border-radius: 6px;
   cursor: pointer;
   color: #999;
   transition: all 0.2s ease;
}

.remove-btn:hover:not(:disabled) {
   background: #fff0f0;
   color: #ff4d4f;
}

.remove-btn:disabled {
   opacity: 0.3;
   cursor: not-allowed;
}

.pagination-wrapper {
   display: flex;
   justify-content: flex-end;
   margin-top: 20px;
}

:deep(.el-pagination) {
   margin-top: 0;
}
</style>
