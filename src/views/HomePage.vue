<template>
  <div class="home-page">
    <div class="scanner-section">
      <h1 class="scanner-title">Upload Image</h1>
      <p class="scanner-subtitle">Take or upload leaf image</p>

      <!-- Preview -->
      <div v-if="previewUrl" class="preview-container">
        <img :src="previewUrl" alt="Leaf preview" class="preview-image" />
        <button class="btn btn-outline btn-sm" @click="clearPreview">✕ Clear</button>
      </div>

      <!-- Actions -->
      <div class="scanner-actions" v-if="!previewUrl && !analyzing">
        <button class="btn btn-outline" type="button" @click="openUpload">Upload</button>
        <input
          ref="fileInputRef"
          id="file-input"
          type="file"
          accept="image/jpeg,image/png,image/webp"
          @change="handleFileSelect"
          hidden
        />
        <button class="btn btn-primary" @click="openCamera">Open Camera</button>
      </div>

      <!-- Demo-only action -->
      <button
        v-if="!previewUrl && !analyzing && isDemoUser"
        class="btn btn-outline btn-full"
        @click="showDemoPicker = true"
        style="margin-top: 1rem;"
      >
        Upload Demo Photo
      </button>

      <!-- Analyze button -->
      <button
        v-if="previewUrl && !analyzing && !result"
        class="btn btn-primary btn-full"
        @click="analyzeImage"
        style="margin-top: 1rem;"
      >
        🔍 Analyze Leaf
      </button>

      <!-- Loading -->
      <div v-if="analyzing" class="analyzing">
        <div class="spinner"></div>
        <p>Analyzing your leaf...</p>
      </div>

      <!-- Result -->
      <div v-if="result" class="result-card">
        <h2 class="result-plant">{{ displayPlantLabel(result.plant) }}</h2>
        <p class="result-confidence">
          Confidence: {{ (result.plant.confidence * 100).toFixed(1) }}%
        </p>
        <h3 class="result-disease">{{ result.disease.label }}</h3>
        <p class="result-confidence">
          Confidence: {{ (result.disease.confidence * 100).toFixed(1) }}%
        </p>
        <div class="result-actions">
          <router-link
            v-if="savedScanId"
            :to="`/history/${savedScanId}`"
            class="btn btn-outline"
          >
            More Info
          </router-link>
          <button class="btn btn-primary" @click="resetScanner">Scan Another</button>
        </div>
      </div>

      <!-- Error -->
      <p v-if="errorMsg" class="error-msg">{{ errorMsg }}</p>
    </div>

    <!-- Camera Guide (first-time) -->
    <CameraGuideModal
      v-if="showGuide"
      @done="handleGuideDone"
    />

    <!-- Camera Modal -->
    <CameraModal
      v-if="showCamera"
      @capture="handleCapture"
      @close="showCamera = false"
    />

    <!-- Demo Image Picker -->
    <DemoImagePicker
      v-if="showDemoPicker"
      @select="handleDemoSelect"
      @close="showDemoPicker = false"
    />
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'
import { useAuthStore } from '../stores/auth'
import { analyzeLeaf } from '../services/api'
import { generateFilename, uploadImageToStorage, saveScan } from '../services/history'
import { computeGreenFraction, isLowGreen } from '../services/greenAnalysis'
import CameraModal from '../components/CameraModal.vue'
import CameraGuideModal from '../components/CameraGuideModal.vue'
import DemoImagePicker from '../components/DemoImagePicker.vue'

const CAMERA_GUIDE_SEEN_KEY = 'leafscan:cameraGuideSeen'

const authStore = useAuthStore()

const previewUrl = ref(null)
const selectedFile = ref(null)
const demoImage = ref(null) // { url, name } when a demo image is chosen
const showCamera = ref(false)
const showGuide = ref(false)
const showDemoPicker = ref(false)
const analyzing = ref(false)
const result = ref(null)
const savedScanId = ref(null)
const errorMsg = ref('')
const fileInputRef = ref(null)
const pendingAction = ref(null) // 'upload' | 'camera'
const greenFraction = ref(null)

const DEMO_USERS = ['demo', 'monash']
const isDemoUser = computed(() => DEMO_USERS.includes(authStore.username))

function displayPlantLabel(plant) {
  if (isLowGreen(greenFraction.value)) return 'Unknown'
  if (!plant?.label) return 'Unknown'
  return plant.confidence < 0.6 ? 'Unknown' : plant.label
}

const MAX_FILE_BYTES = 10 * 1024 * 1024
const ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/webp']

function handleFileSelect(event) {
  const file = event.target.files[0]
  if (!file) return
  if (!ALLOWED_TYPES.includes(file.type)) {
    errorMsg.value = 'Please choose a JPEG, PNG, or WebP image.'
    event.target.value = ''
    return
  }
  if (file.size > MAX_FILE_BYTES) {
    errorMsg.value = 'Image is too large (max 10MB).'
    event.target.value = ''
    return
  }
  errorMsg.value = ''
  selectedFile.value = file
  previewUrl.value = URL.createObjectURL(file)
}

function hasSeenGuide() {
  return !isDemoUser.value && localStorage.getItem(CAMERA_GUIDE_SEEN_KEY) === 'true'
}

function openUpload() {
  if (hasSeenGuide()) {
    fileInputRef.value?.click()
  } else {
    pendingAction.value = 'upload'
    showGuide.value = true
  }
}

function openCamera() {
  if (hasSeenGuide()) {
    showCamera.value = true
  } else {
    pendingAction.value = 'camera'
    showGuide.value = true
  }
}

function handleGuideDone() {
  showGuide.value = false
  if (!isDemoUser.value) {
    localStorage.setItem(CAMERA_GUIDE_SEEN_KEY, 'true')
  }
  const action = pendingAction.value
  pendingAction.value = null
  if (action === 'upload') {
    fileInputRef.value?.click()
  } else {
    showCamera.value = true
  }
}

function handleCapture({ file, dataUrl }) {
  selectedFile.value = file
  previewUrl.value = dataUrl
  showCamera.value = false
}

function handleDemoSelect({ url, name }) {
  errorMsg.value = ''
  selectedFile.value = null
  demoImage.value = { url, name }
  previewUrl.value = url
  showDemoPicker.value = false
}

function clearPreview() {
  if (previewUrl.value && !demoImage.value) URL.revokeObjectURL(previewUrl.value)
  previewUrl.value = null
  selectedFile.value = null
  demoImage.value = null
  result.value = null
  savedScanId.value = null
  errorMsg.value = ''
  greenFraction.value = null
}

function resetScanner() {
  clearPreview()
}

async function analyzeImage() {
  if (!selectedFile.value && !demoImage.value) return
  analyzing.value = true
  errorMsg.value = ''
  result.value = null
  greenFraction.value = null

  try {
    let filename, imageUrl
    if (demoImage.value) {
      // Demo flow — image already in Firebase Storage at /demo/*, reuse the URL
      filename = generateFilename(authStore.username, demoImage.value.name)
      imageUrl = demoImage.value.url
    } else {
      filename = generateFilename(authStore.username, selectedFile.value.name)
      imageUrl = await uploadImageToStorage(authStore.uid, filename, selectedFile.value)
    }

    const greenPromise = computeGreenFraction(previewUrl.value)
    const data = await analyzeLeaf(imageUrl, filename)
    greenFraction.value = await greenPromise
    result.value = data

    // 4. Save full result to Firebase RTDB
    const scanData = {
      filename: data.filename,
      imageUrl: imageUrl,
      plant: data.plant,
      disease: data.disease,
      timestamp: data.timestamp,
      model: data.model || null,
    }
    if (greenFraction.value != null) scanData.greenFraction = greenFraction.value

    const scanId = await saveScan(authStore.uid, scanData)
    savedScanId.value = scanId
  } catch (e) {
    errorMsg.value = 'Failed to analyze image. Please try again.'
    console.error(e)
  } finally {
    analyzing.value = false
  }
}
</script>

<style scoped>
.home-page {
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: calc(100vh - var(--header-height));
  padding: 2rem 1.5rem;
}

.scanner-section {
  text-align: center;
  width: 100%;
  max-width: 420px;
}

.scanner-title {
  font-size: 1.4rem;
  font-weight: 700;
  color: var(--color-primary);
  margin-bottom: 0.25rem;
}

.scanner-subtitle {
  font-size: 0.9rem;
  color: var(--color-text-muted);
  margin-bottom: 2rem;
}

.scanner-actions {
  display: flex;
  gap: 1rem;
  justify-content: center;
}

.scanner-actions .btn {
  min-width: 130px;
}

/* Preview */
.preview-container {
  margin-bottom: 1rem;
  position: relative;
}

.preview-image {
  width: 100%;
  max-height: 300px;
  object-fit: contain;
  border-radius: var(--radius-md);
  border: 2px solid var(--color-border);
}

.preview-container .btn-sm {
  position: absolute;
  top: 8px;
  right: 8px;
  padding: 0.3rem 0.7rem;
  font-size: 0.75rem;
}

/* Analyzing */
.analyzing {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 1rem;
  padding: 2rem;
  color: var(--color-text-muted);
}

.spinner {
  width: 40px;
  height: 40px;
  border: 4px solid var(--color-border);
  border-top-color: var(--color-primary);
  border-radius: 50%;
  animation: spin 0.8s linear infinite;
}

@keyframes spin {
  to { transform: rotate(360deg); }
}

/* Result */
.result-card {
  background: var(--color-surface);
  border-radius: var(--radius-lg);
  box-shadow: var(--shadow-card);
  padding: 1.5rem;
  margin-top: 1.5rem;
  animation: fadeInUp 0.4s ease-out;
}

.result-plant {
  font-size: 1.4rem;
  font-weight: 700;
  color: var(--color-primary-dark);
  margin-bottom: 0.15rem;
}

.result-disease {
  font-size: 1.1rem;
  font-weight: 600;
  color: var(--color-text);
  margin-top: 0.75rem;
  margin-bottom: 0.15rem;
}

.result-confidence {
  font-size: 0.9rem;
  color: var(--color-text-muted);
}

.result-actions {
  display: flex;
  gap: 0.75rem;
  justify-content: center;
  margin-top: 1rem;
}

.error-msg {
  color: #c0392b;
  font-size: 0.85rem;
  margin-top: 1rem;
}

@keyframes fadeInUp {
  from { opacity: 0; transform: translateY(16px); }
  to { opacity: 1; transform: translateY(0); }
}
</style>
