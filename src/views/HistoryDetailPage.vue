<template>
  <div class="detail-page">
    <div v-if="loading" class="detail-loading">
      <div class="spinner"></div>
      <p>Loading scan...</p>
    </div>

    <template v-else-if="scan">
      <div class="detail-image-wrap">
        <img :src="scan.imageUrl" :alt="scan.disease?.label" class="detail-image" />
      </div>

      <div class="detail-info">
        <!-- Plant classification -->
        <h1 class="detail-plant">{{ displayPlantLabel(scan.plant) }}</h1>
        <p class="detail-confidence">
          Confidence: {{ formatConfidence(scan.plant?.confidence) }}
        </p>

        <!-- Plant top_k -->
        <div v-if="scan.plant?.top_k?.length" class="top-k-section">
          <h4 class="top-k-title">Plant Predictions</h4>
          <div class="top-k-list">
            <div v-for="(item, i) in scan.plant.top_k" :key="'p' + i" class="top-k-item">
              <span class="top-k-label">{{ item.label }}</span>
              <div class="top-k-bar-wrap">
                <div class="top-k-bar" :style="{ width: (item.confidence * 100) + '%' }"></div>
              </div>
              <span class="top-k-pct">{{ (item.confidence * 100).toFixed(1) }}%</span>
            </div>
          </div>
        </div>

        <!-- Disease classification -->
        <h2 class="detail-disease">{{ scan.disease?.label || 'Unknown Disease' }}</h2>
        <p class="detail-confidence">
          Confidence: {{ formatConfidence(scan.disease?.confidence) }}
        </p>

        <!-- Disease top_k -->
        <div v-if="scan.disease?.top_k?.length" class="top-k-section">
          <h4 class="top-k-title">Disease Predictions</h4>
          <div class="top-k-list">
            <div v-for="(item, i) in scan.disease.top_k" :key="'d' + i" class="top-k-item">
              <span class="top-k-label">{{ item.label }}</span>
              <div class="top-k-bar-wrap">
                <div class="top-k-bar" :style="{ width: (item.confidence * 100) + '%' }"></div>
              </div>
              <span class="top-k-pct">{{ (item.confidence * 100).toFixed(1) }}%</span>
            </div>
          </div>
        </div>
      </div>

      <div class="detail-meta">
        <p>Date: {{ formatDate(scan.createdAt) }}</p>
        <p v-if="scan.filename" class="detail-filename">File: {{ scan.filename }}</p>
      </div>
    </template>

    <div v-else class="detail-empty">
      <p>Scan not found.</p>
      <router-link to="/history" class="btn btn-outline">← Back to History</router-link>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { useRoute } from 'vue-router'
import { useAuthStore } from '../stores/auth'
import { getScan } from '../services/history'

const route = useRoute()
const authStore = useAuthStore()

const scan = ref(null)
const loading = ref(true)

function displayPlantLabel(plant) {
  if (!plant?.label) return 'Unknown'
  return plant.confidence < 0.5 ? 'Unknown' : plant.label
}

function formatConfidence(val) {
  if (val == null) return '—'
  return (val * 100).toFixed(1) + '%'
}

function formatDate(isoString) {
  if (!isoString) return ''
  const d = new Date(isoString)
  const day = String(d.getDate()).padStart(2, '0')
  const month = String(d.getMonth() + 1).padStart(2, '0')
  const year = d.getFullYear()
  const hours = String(d.getHours()).padStart(2, '0')
  const mins = String(d.getMinutes()).padStart(2, '0')
  return `${day}/${month}/${year} ${hours}:${mins}`
}

onMounted(async () => {
  try {
    const scanId = route.params.id
    scan.value = await getScan(authStore.uid, scanId)
  } catch (e) {
    console.error('Failed to load scan:', e)
  } finally {
    loading.value = false
  }
})
</script>

<style scoped>
.detail-page {
  max-width: 600px;
  margin: 0 auto;
  padding: 0 0 2rem;
}

.detail-loading,
.detail-empty {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 1rem;
  padding: 3rem 1rem;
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

/* Image */
.detail-image-wrap {
  width: 100%;
  background: #f0f0f0;
}

.detail-image {
  width: 100%;
  max-height: 350px;
  object-fit: cover;
  display: block;
}

/* Info */
.detail-info {
  padding: 1.5rem;
}

.detail-plant {
  font-size: 1.6rem;
  font-weight: 700;
  color: var(--color-primary-dark);
  margin-bottom: 0.15rem;
}

.detail-disease {
  font-size: 1.3rem;
  font-weight: 600;
  color: var(--color-text);
  margin-top: 1.5rem;
  margin-bottom: 0.15rem;
}

.detail-confidence {
  font-size: 0.95rem;
  color: var(--color-text-muted);
  margin-bottom: 0.75rem;
}

/* Top-K bars */
.top-k-section {
  margin-top: 0.5rem;
  margin-bottom: 0.5rem;
}

.top-k-title {
  font-size: 0.85rem;
  font-weight: 600;
  color: var(--color-text-muted);
  margin-bottom: 0.5rem;
  text-transform: uppercase;
  letter-spacing: 0.03em;
}

.top-k-list {
  display: flex;
  flex-direction: column;
  gap: 0.4rem;
}

.top-k-item {
  display: flex;
  align-items: center;
  gap: 0.5rem;
}

.top-k-label {
  font-size: 0.85rem;
  min-width: 110px;
  color: var(--color-text);
}

.top-k-bar-wrap {
  flex: 1;
  height: 8px;
  background: var(--color-border);
  border-radius: 4px;
  overflow: hidden;
}

.top-k-bar {
  height: 100%;
  background: var(--color-primary);
  border-radius: 4px;
  transition: width 0.4s ease;
}

.top-k-pct {
  font-size: 0.8rem;
  color: var(--color-text-muted);
  min-width: 45px;
  text-align: right;
}

/* Meta */
.detail-meta {
  padding: 0 1.5rem;
  font-size: 0.85rem;
  color: var(--color-text-muted);
}

.detail-filename {
  font-family: monospace;
  font-size: 0.75rem;
  word-break: break-all;
}
</style>
