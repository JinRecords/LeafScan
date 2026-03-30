<template>
  <div class="history-page">
    <h1 class="history-title">History</h1>

    <div v-if="loading" class="history-loading">
      <div class="spinner"></div>
      <p>Loading scans...</p>
    </div>

    <div v-else-if="scans.length === 0" class="history-empty">
      <p>No scans yet.</p>
      <router-link to="/home" class="btn btn-primary">Start Scanning</router-link>
    </div>

    <div v-else class="scan-list">
      <ScanCard
        v-for="scan in scans"
        :key="scan.id"
        :scan="scan"
        @deleted="handleDeleted"
      />
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { useAuthStore } from '../stores/auth'
import { getScans } from '../services/history'
import ScanCard from '../components/ScanCard.vue'

const authStore = useAuthStore()
const scans = ref([])
const loading = ref(true)

function handleDeleted(scanId) {
  scans.value = scans.value.filter(s => s.id !== scanId)
}

onMounted(async () => {
  try {
    scans.value = await getScans(authStore.uid)
  } catch (e) {
    console.error('Failed to load scans:', e)
  } finally {
    loading.value = false
  }
})
</script>

<style scoped>
.history-page {
  padding: 1.5rem;
  max-width: 600px;
  margin: 0 auto;
}

.history-title {
  font-size: 1.6rem;
  font-weight: 700;
  color: var(--color-primary);
  margin-bottom: 1.5rem;
}

.history-loading {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 1rem;
  padding: 3rem;
  color: var(--color-text-muted);
}

.spinner {
  width: 36px;
  height: 36px;
  border: 3px solid var(--color-border);
  border-top-color: var(--color-primary);
  border-radius: 50%;
  animation: spin 0.8s linear infinite;
}

@keyframes spin {
  to { transform: rotate(360deg); }
}

.history-empty {
  text-align: center;
  padding: 3rem 1rem;
  color: var(--color-text-muted);
}

.history-empty .btn {
  margin-top: 1rem;
}

.scan-list {
  display: flex;
  flex-direction: column;
  gap: 1rem;
}
</style>
