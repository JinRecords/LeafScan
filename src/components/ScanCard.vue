<template>
  <div class="scan-card">
    <div class="scan-thumb">
      <img :src="scan.imageUrl" :alt="scan.disease" />
    </div>

    <div class="scan-meta">
      <h3 class="scan-disease">{{ scan.disease }}</h3>
      <p class="scan-uncertainty">Uncertainty: {{ uncertaintyDisplay }}%</p>
      <p class="scan-date">date: {{ formattedDate }}</p>

      <router-link :to="`/history/${scan.id}`" class="btn btn-outline btn-sm">
        More Info
      </router-link>
    </div>
  </div>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({
  scan: {
    type: Object,
    required: true
  }
})

const uncertaintyDisplay = computed(() => {
  if (props.scan.uncertainty != null) return props.scan.uncertainty.toFixed(1)
  if (props.scan.confidence != null) return (100 - props.scan.confidence).toFixed(1)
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
}

.scan-card:hover {
  transform: translateY(-2px);
  box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1);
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

.scan-disease {
  font-size: 1.1rem;
  font-weight: 700;
  color: var(--color-primary-dark);
  margin-bottom: 0.2rem;
}

.scan-uncertainty {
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
