<template>
  <div class="detail-page">
    <div v-if="loading" class="detail-loading">
      <div class="spinner"></div>
      <p>Loading scan...</p>
    </div>

    <template v-else-if="scan">
      <div class="detail-image-wrap">
        <img :src="scan.imageUrl" :alt="scan.disease" class="detail-image" />
      </div>

      <div class="detail-info">
        <h1 class="detail-disease">{{ scan.disease }}</h1>
        <p class="detail-uncertainty">
          uncertainty: {{ scan.uncertainty?.toFixed(1) || (100 - scan.confidence).toFixed(1) }}%
        </p>

        <div class="detail-solutions">
          <div v-if="treatmentLoading" class="treatment-loading">
            <div class="spinner spinner-sm"></div>
            <p>Fetching recommendations...</p>
          </div>
          <p v-else-if="treatment" class="treatment-text">{{ treatment }}</p>
          <p v-else class="treatment-text treatment-fallback">
            Treatment recommendations will be provided by the AI system once the backend is connected.
          </p>
        </div>
      </div>

      <div class="detail-meta">
        <p>Date: {{ formatDate(scan.createdAt) }}</p>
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
import { getTreatment } from '../services/api'

const route = useRoute()
const authStore = useAuthStore()

const scan = ref(null)
const loading = ref(true)
const treatment = ref('')
const treatmentLoading = ref(false)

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

    if (scan.value && scan.value.disease) {
      // Check if recommendations are already saved
      if (scan.value.recommendations) {
        treatment.value = scan.value.recommendations
      } else {
        fetchTreatment(scan.value.disease)
      }
    }
  } catch (e) {
    console.error('Failed to load scan:', e)
  } finally {
    loading.value = false
  }
})

async function fetchTreatment(disease) {
  treatmentLoading.value = true
  try {
    const data = await getTreatment(disease)
    treatment.value = data.recommendations || data.text || ''
  } catch (e) {
    console.error('Failed to fetch treatment:', e)
  } finally {
    treatmentLoading.value = false
  }
}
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

.spinner-sm {
  width: 24px;
  height: 24px;
  border-width: 2.5px;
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

.detail-disease {
  font-size: 1.6rem;
  font-weight: 700;
  color: var(--color-primary-dark);
  margin-bottom: 0.25rem;
}

.detail-uncertainty {
  font-size: 0.95rem;
  color: var(--color-text-muted);
  margin-bottom: 1.5rem;
}

.detail-solutions {
  margin-top: 0.5rem;
}

.treatment-loading {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  color: var(--color-text-muted);
  font-size: 0.9rem;
}

.treatment-text {
  font-size: 1rem;
  line-height: 1.65;
  color: var(--color-text);
}

.treatment-fallback {
  color: var(--color-text-muted);
  font-style: italic;
}

.detail-meta {
  padding: 0 1.5rem;
  font-size: 0.85rem;
  color: var(--color-text-muted);
}
</style>
