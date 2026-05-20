<template>
  <div class="scan-card">
    <!-- Delete button -->
    <button class="delete-btn" @click.stop="handleDelete" :disabled="deleting" title="Delete scan">
      🗑️
    </button>

    <div class="scan-thumb">
      <img :src="scan.imageUrl" :alt="scan.plant?.label" />
    </div>

    <div class="scan-meta">
      <h3 class="scan-plant">{{ plantLabel }}</h3>
      <p class="scan-disease">{{ scan.disease?.label || '—' }}</p>
      <p class="scan-confidence">
        Confidence: {{ confidenceDisplay }}
      </p>
      <p class="scan-date">{{ formattedDate }}</p>

      <router-link :to="`/history/${scan.id}`" class="btn btn-outline btn-sm">
        More Info
      </router-link>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { useAuthStore } from '../stores/auth'
import { deleteScan } from '../services/history'
import { computeGreenFraction, isLowGreen } from '../services/greenAnalysis'

const props = defineProps({
  scan: {
    type: Object,
    required: true
  }
})

const emit = defineEmits(['deleted'])
const authStore = useAuthStore()
const deleting = ref(false)
const greenFraction = ref(props.scan.greenFraction ?? null)

onMounted(async () => {
  if (greenFraction.value == null && props.scan.imageUrl) {
    greenFraction.value = await computeGreenFraction(props.scan.imageUrl)
  }
})

async function handleDelete() {
  if (!confirm('Delete this scan?')) return
  deleting.value = true
  try {
    await deleteScan(authStore.uid, props.scan.id, props.scan.filename)
    emit('deleted', props.scan.id)
  } catch (e) {
    console.error('Failed to delete scan:', e)
    alert('Failed to delete scan')
  } finally {
    deleting.value = false
  }
}

const plantLabel = computed(() => {
  if (isLowGreen(greenFraction.value)) return 'Unknown'
  const plant = props.scan.plant
  if (!plant?.label) return 'Unknown'
  return plant.confidence < 0.6 ? 'Unknown' : plant.label
})

const confidenceDisplay = computed(() => {
  const conf = props.scan.disease?.confidence
  if (conf != null) return (conf * 100).toFixed(1) + '%'
  return '—'
})

const formattedDate = computed(() => {
  if (!props.scan.createdAt) return ''
  const d = new Date(props.scan.createdAt)
  const day = String(d.getDate()).padStart(2, '0')
  const month = String(d.getMonth() + 1).padStart(2, '0')
  const year = d.getFullYear()
  const hours = String(d.getHours()).padStart(2, '0')
  const mins = String(d.getMinutes()).padStart(2, '0')
  return `${day}/${month}/${year} ${hours}:${mins}`
})
</script>

<style scoped>
.scan-card {
  display: flex;
  gap: 1rem;
  background: var(--color-surface);
  border-radius: var(--radius-md);
  box-shadow: var(--shadow-card);
  overflow: hidden;
  transition: transform 0.2s, box-shadow 0.2s;
  position: relative;
}

.scan-card:hover {
  transform: translateY(-2px);
  box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1);
}

/* Delete button */
.delete-btn {
  position: absolute;
  top: 6px;
  right: 6px;
  background: rgba(255, 255, 255, 0.85);
  border: none;
  border-radius: 50%;
  width: 30px;
  height: 30px;
  font-size: 0.85rem;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  opacity: 0;
  transition: opacity 0.2s, background 0.2s;
  z-index: 2;
}

.scan-card:hover .delete-btn {
  opacity: 1;
}

.delete-btn:hover {
  background: #fee2e2;
}

.delete-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.scan-thumb {
  width: 130px;
  min-height: 130px;
  flex-shrink: 0;
}

.scan-thumb img {
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.scan-meta {
  padding: 0.75rem 0.75rem 0.75rem 0;
  display: flex;
  flex-direction: column;
  justify-content: center;
}

.scan-plant {
  font-size: 1.1rem;
  font-weight: 700;
  color: var(--color-primary-dark);
  margin-bottom: 0.1rem;
}

.scan-disease {
  font-size: 0.9rem;
  color: var(--color-text);
  margin-bottom: 0.15rem;
}

.scan-confidence {
  font-size: 0.85rem;
  color: var(--color-text-muted);
  margin-bottom: 0.1rem;
}

.scan-date {
  font-size: 0.8rem;
  color: var(--color-text-muted);
  margin-bottom: 0.5rem;
}

.btn-sm {
  padding: 0.35rem 0.75rem;
  font-size: 0.8rem;
  display: inline-block;
  width: fit-content;
}
</style>
