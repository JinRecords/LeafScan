<template>
  <div class="demo-overlay" @click.self="$emit('close')">
    <div class="demo-modal">
      <div class="demo-header">
        <h2 class="demo-title">Choose a Demo Leaf</h2>
        <button class="demo-close" @click="$emit('close')" aria-label="Close">✕</button>
      </div>

      <div v-if="loading" class="demo-state">
        <div class="spinner"></div>
        <p>Loading demo images...</p>
      </div>

      <p v-else-if="error" class="demo-error">{{ error }}</p>

      <div v-else class="demo-grid">
        <button
          v-for="img in images"
          :key="img.name"
          class="demo-tile"
          :disabled="selecting"
          @click="select(img)"
        >
          <div class="demo-thumb">
            <img :src="img.url" :alt="img.name" />
          </div>
          <span class="demo-label">{{ img.name }}</span>
        </button>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { ref as storageRef, getDownloadURL } from 'firebase/storage'
import { storage } from '../firebase'

const emit = defineEmits(['select', 'close'])

const DEMO_FILES = ['leaf1.png', 'leaf2.png', 'leaf3.png']

const images = ref([])
const loading = ref(true)
const error = ref('')
const selecting = ref(false)

onMounted(async () => {
  try {
    const results = await Promise.all(
      DEMO_FILES.map(async (name) => {
        const url = await getDownloadURL(storageRef(storage, `demo/${name}`))
        return { name, url }
      })
    )
    images.value = results
  } catch (e) {
    console.error('Failed to load demo images:', e)
    error.value = 'Failed to load demo images.'
  } finally {
    loading.value = false
  }
})

async function select(img) {
  if (selecting.value) return
  selecting.value = true
  try {
    const response = await fetch(img.url)
    if (!response.ok) throw new Error(`HTTP ${response.status}`)
    const blob = await response.blob()
    const type = blob.type && blob.type.startsWith('image/') ? blob.type : 'image/png'
    const file = new File([blob], img.name, { type })
    emit('select', { file })
  } catch (e) {
    console.error('Failed to fetch demo image:', e)
    error.value = 'Failed to load image. Please try again.'
    selecting.value = false
  }
}
</script>

<style scoped>
.demo-overlay {
  position: fixed;
  inset: 0;
  z-index: 1000;
  background: rgba(0, 0, 0, 0.6);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 1rem;
}

.demo-modal {
  background: var(--color-surface);
  border-radius: var(--radius-lg);
  width: 100%;
  max-width: 480px;
  max-height: 90vh;
  overflow-y: auto;
  box-shadow: var(--shadow-card-hover);
  animation: fadeInUp 0.25s ease-out;
}

.demo-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 1rem 1.25rem;
  border-bottom: 1px solid var(--color-border);
}

.demo-title {
  font-size: 1.1rem;
  font-weight: 700;
  color: var(--color-primary-dark);
}

.demo-close {
  background: transparent;
  border: none;
  font-size: 1.1rem;
  cursor: pointer;
  color: var(--color-text-muted);
  padding: 0.25rem 0.5rem;
  border-radius: var(--radius-sm);
}

.demo-close:hover {
  background: var(--color-bg);
  color: var(--color-text);
}

.demo-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 0.75rem;
  padding: 2rem;
  color: var(--color-text-muted);
}

.demo-error {
  padding: 1.5rem;
  color: #c0392b;
  text-align: center;
  font-size: 0.9rem;
}

.demo-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
  gap: 0.75rem;
  padding: 1rem;
}

.demo-tile {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 0.4rem;
  background: var(--color-surface);
  border: 2px solid var(--color-border);
  border-radius: var(--radius-md);
  padding: 0.5rem;
  cursor: pointer;
  font-family: inherit;
  transition: border-color 0.15s, transform 0.15s, background 0.15s;
}

.demo-tile:hover:not(:disabled) {
  border-color: var(--color-primary);
  background: var(--color-primary-light);
}

.demo-tile:active:not(:disabled) {
  transform: scale(0.97);
}

.demo-tile:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.demo-thumb {
  width: 100%;
  aspect-ratio: 1 / 1;
  overflow: hidden;
  border-radius: var(--radius-sm);
  background: var(--color-bg);
}

.demo-thumb img {
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.demo-label {
  font-size: 0.85rem;
  font-weight: 500;
  color: var(--color-text);
}

.spinner {
  width: 36px;
  height: 36px;
  border: 4px solid var(--color-border);
  border-top-color: var(--color-primary);
  border-radius: 50%;
  animation: spin 0.8s linear infinite;
}

@keyframes spin {
  to { transform: rotate(360deg); }
}

@keyframes fadeInUp {
  from { opacity: 0; transform: translateY(12px); }
  to { opacity: 1; transform: translateY(0); }
}
</style>
