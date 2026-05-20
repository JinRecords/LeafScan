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

        <!-- AI Recommendation -->
        <div class="ai-section">
          <div v-if="aiText || aiStreaming" class="ai-output">
            <h4 class="ai-title">AI Recommendation</h4>
            <div class="ai-text markdown-body" v-html="aiHtml"></div>
            <span v-if="aiStreaming" class="ai-cursor">▍</span>
            <p v-if="scan.aiRecommendation?.generatedAt && !aiStreaming" class="ai-meta">
              Generated {{ formatDate(scan.aiRecommendation.generatedAt) }}
            </p>
          </div>

          <button
            class="btn btn-primary btn-full ai-btn"
            :disabled="aiDisabled || aiStreaming"
            :title="plantUnknown ? 'Plant could not be identified — recommendation unavailable' : (plantHealthy ? 'Plant looks healthy — no recommendation needed' : '')"
            @click="generateAiRecommendation"
          >
            <span v-if="aiStreaming">Generating…</span>
            <span v-else-if="hasAiRecommendation">Try again</span>
            <span v-else>AI Recommendation</span>
          </button>

          <p v-if="aiError" class="error-msg">{{ aiError }}</p>
        </div>
      </div>

      <div class="detail-meta">
        <div class="detail-meta-text">
          <p>Date: {{ formatDate(scan.createdAt) }}</p>
          <p v-if="scan.filename" class="detail-filename">File: {{ scan.filename }}</p>
        </div>
        <button class="btn btn-outline btn-export" @click="exportData">
          Export Data
        </button>
      </div>
    </template>

    <div v-else class="detail-empty">
      <p>Scan not found.</p>
      <router-link to="/history" class="btn btn-outline">← Back to History</router-link>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { useRoute } from 'vue-router'
import { useAuthStore } from '../stores/auth'
import { marked } from 'marked'
import { getScan, saveAiRecommendation } from '../services/history'
import { streamRecommendation, isHealthy } from '../services/gemini'
import { computeGreenFraction, isLowGreen } from '../services/greenAnalysis'

marked.setOptions({ gfm: true, breaks: true })

const route = useRoute()
const authStore = useAuthStore()

const scan = ref(null)
const loading = ref(true)
const greenFraction = ref(null)

const aiText = ref('')
const aiStreaming = ref(false)
const aiError = ref('')

const lowGreen = computed(() => isLowGreen(greenFraction.value))
const plantHealthy = computed(() => isHealthy(scan.value?.disease?.label))
const plantUnknown = computed(() => {
  if (lowGreen.value) return true
  const plant = scan.value?.plant
  return !plant?.label || plant.confidence < 0.6
})
const hasAiRecommendation = computed(() => !!scan.value?.aiRecommendation?.text)
const aiDisabled = computed(() => !scan.value || plantHealthy.value || plantUnknown.value)
const aiHtml = computed(() => aiText.value ? marked.parse(aiText.value) : '')

function displayPlantLabel(plant) {
  if (lowGreen.value) return 'Unknown'
  if (!plant?.label) return 'Unknown'
  return plant.confidence < 0.6 ? 'Unknown' : plant.label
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

function exportData() {
  if (!scan.value) return

  const topThree = (arr) =>
    (arr || []).slice(0, 3).map((item) => ({
      label: item.label,
      confidence: item.confidence,
      confidencePercent: (item.confidence * 100).toFixed(1) + '%',
    }))

  const payload = {
    leafType: displayPlantLabel(scan.value.plant),
    imageUrl: scan.value.imageUrl,
    topLeafPredictions: topThree(scan.value.plant?.top_k),
    topDiseasePredictions: topThree(scan.value.disease?.top_k),
    resultDate: scan.value.createdAt,
    model: scan.value.model || null,
    aiRecommendation: scan.value.aiRecommendation?.text || null,
  }

  const json = JSON.stringify(payload, null, 2)
  const blob = new Blob([json], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const baseName = (scan.value.filename || 'leafscan-result').replace(/\.[^.]+$/, '')
  const a = document.createElement('a')
  a.href = url
  a.download = `${baseName}.json`
  document.body.appendChild(a)
  a.click()
  document.body.removeChild(a)
  URL.revokeObjectURL(url)
}

async function generateAiRecommendation() {
  if (!scan.value || aiDisabled.value || aiStreaming.value) return

  aiError.value = ''
  aiText.value = ''
  aiStreaming.value = true

  try {
    const plantLabel = displayPlantLabel(scan.value.plant)
    const diseaseLabel = scan.value.disease?.label || 'Unknown'

    for await (const chunk of streamRecommendation(plantLabel, diseaseLabel)) {
      aiText.value += chunk
    }

    const finalText = aiText.value.trim()
    if (!finalText) throw new Error('Empty response from Gemini.')

    await saveAiRecommendation(authStore.uid, scan.value.id, finalText)
    scan.value.aiRecommendation = {
      text: finalText,
      generatedAt: new Date().toISOString()
    }
  } catch (e) {
    console.error('AI recommendation failed:', e)
    aiError.value = 'Could not generate recommendation. Please try again.'
  } finally {
    aiStreaming.value = false
  }
}

onMounted(async () => {
  try {
    const scanId = route.params.id
    scan.value = await getScan(authStore.uid, scanId)
    if (scan.value?.aiRecommendation?.text) {
      aiText.value = scan.value.aiRecommendation.text
    }
    if (scan.value?.greenFraction != null) {
      greenFraction.value = scan.value.greenFraction
    }
  } catch (e) {
    console.error('Failed to load scan:', e)
  } finally {
    loading.value = false
  }

  if (greenFraction.value == null && scan.value?.imageUrl) {
    computeGreenFraction(scan.value.imageUrl).then(f => {
      greenFraction.value = f
    })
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

/* AI Recommendation */
.ai-section {
  margin-top: 1.5rem;
}

.ai-btn {
  width: 100%;
  margin-top: 1rem;
}

.ai-btn:disabled {
  opacity: 0.55;
  cursor: not-allowed;
  filter: grayscale(0.4);
}

.ai-output {
  margin-top: 1rem;
  padding: 1rem;
  background: var(--color-surface, #f8f8f8);
  border: 1px solid var(--color-border);
  border-radius: var(--radius-md, 8px);
  animation: fadeIn 0.3s ease;
}

.ai-title {
  font-size: 0.85rem;
  font-weight: 600;
  color: var(--color-text-muted);
  margin-bottom: 0.5rem;
  text-transform: uppercase;
  letter-spacing: 0.03em;
}

.ai-text {
  font-size: 0.95rem;
  line-height: 1.55;
  color: var(--color-text);
}

.markdown-body :deep(p) {
  margin: 0 0 0.6rem;
}
.markdown-body :deep(p:last-child) { margin-bottom: 0; }
.markdown-body :deep(strong) { font-weight: 700; }
.markdown-body :deep(em) { font-style: italic; }
.markdown-body :deep(ul),
.markdown-body :deep(ol) {
  margin: 0.4rem 0 0.6rem;
  padding-left: 1.4rem;
}
.markdown-body :deep(li) { margin: 0.2rem 0; }
.markdown-body :deep(h1),
.markdown-body :deep(h2),
.markdown-body :deep(h3),
.markdown-body :deep(h4) {
  font-size: 1rem;
  font-weight: 700;
  margin: 0.6rem 0 0.3rem;
  color: var(--color-text);
}
.markdown-body :deep(code) {
  background: rgba(0, 0, 0, 0.06);
  padding: 0.05rem 0.3rem;
  border-radius: 3px;
  font-size: 0.85em;
}
.markdown-body :deep(a) {
  color: var(--color-primary);
  text-decoration: underline;
}

.ai-cursor {
  display: inline-block;
  margin-top: -0.2rem;
  color: var(--color-primary);
  animation: blink 1s steps(2, start) infinite;
}

.ai-meta {
  margin-top: 0.6rem;
  font-size: 0.75rem;
  color: var(--color-text-muted);
}

.error-msg {
  margin-top: 0.6rem;
  color: #c0392b;
  font-size: 0.85rem;
}

@keyframes blink {
  to { visibility: hidden; }
}

@keyframes fadeIn {
  from { opacity: 0; }
  to { opacity: 1; }
}

/* Meta */
.detail-meta {
  padding: 0 1.5rem;
  font-size: 0.85rem;
  color: var(--color-text-muted);
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 1rem;
}

.detail-meta-text {
  min-width: 0;
  flex: 1;
}

.detail-filename {
  font-family: monospace;
  font-size: 0.75rem;
  word-break: break-all;
}

.btn-export {
  flex-shrink: 0;
  padding: 0.4rem 0.8rem;
  font-size: 0.8rem;
  white-space: nowrap;
}
</style>
