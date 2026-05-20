<template>
  <div class="camera-overlay" @click.self="$emit('close')">
    <div class="camera-container">
      <div
        class="video-wrapper"
        @touchstart="onTouchStart"
        @touchmove="onTouchMove"
        @touchend="onTouchEnd"
        @touchcancel="onTouchEnd"
      >
        <video
          ref="videoEl"
          autoplay
          playsinline
          class="camera-video"
          :style="videoStyle"
        ></video>
        
        <!-- Dotted leaf outline overlay -->
        <div class="leaf-overlay-guide">
          <svg viewBox="0 0 100 120" preserveAspectRatio="none">
            <!-- Leaf body -->
            <path d="M 50,5 C 90,40 85,85 50,105 C 15,85 10,40 50,5 Z" 
                  fill="none" 
                  stroke="rgba(255,255,255,0.6)" 
                  stroke-width="2" 
                  stroke-dasharray="4,4" />
            <!-- Stem -->
            <line x1="50" y1="105" x2="50" y2="115" 
                  stroke="rgba(255,255,255,0.6)" 
                  stroke-width="2" 
                  stroke-dasharray="4,4" />
            <!-- Center vein -->
            <path d="M 50,105 Q 45,60 50,10" 
                  fill="none" 
                  stroke="rgba(255,255,255,0.3)" 
                  stroke-width="1" />
          </svg>
        </div>
      </div>

      <div class="camera-controls">
        <button class="camera-btn camera-cancel" @click="$emit('close')">✕</button>
        <button class="camera-btn camera-capture" @click="capture"></button>
        <button
          v-if="torchSupported"
          class="camera-btn camera-flash"
          :class="{ 'flash-on': torchOn }"
          @click="toggleTorch"
          :aria-label="torchOn ? 'Turn flash off' : 'Turn flash on'"
        >
          <svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true">
            <path d="M13 2 L4 14 L11 14 L10 22 L20 9 L13 9 Z"
                  :fill="torchOn ? '#111' : 'none'"
                  :stroke="torchOn ? '#111' : 'white'"
                  stroke-width="2"
                  stroke-linejoin="round" />
          </svg>
        </button>
        <div v-else style="width: 48px;"></div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onUnmounted } from 'vue'

const emit = defineEmits(['capture', 'close'])
const videoEl = ref(null)
const torchSupported = ref(false)
const torchOn = ref(false)
const zoom = ref(1)
let stream = null
let videoTrack = null
let usesHardwareZoom = false
let minZoom = 1
let maxZoom = 1
let zoomStep = 0.1
let pinchStartDistance = 0
let pinchStartZoom = 1

const videoStyle = computed(() =>
  usesHardwareZoom || zoom.value === 1 ? {} : { transform: `scale(${zoom.value})` }
)

onMounted(async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 960 } }
    })
    if (videoEl.value) {
      videoEl.value.srcObject = stream
    }
    videoTrack = stream.getVideoTracks()[0]
    const capabilities = videoTrack.getCapabilities ? videoTrack.getCapabilities() : {}
    torchSupported.value = !!capabilities.torch

    if (capabilities.zoom) {
      usesHardwareZoom = true
      minZoom = capabilities.zoom.min ?? 1
      maxZoom = capabilities.zoom.max ?? 1
      zoomStep = capabilities.zoom.step ?? 0.1
      const settings = videoTrack.getSettings ? videoTrack.getSettings() : {}
      zoom.value = settings.zoom ?? minZoom
    } else {
      usesHardwareZoom = false
      minZoom = 1
      maxZoom = 4
      zoom.value = 1
    }
  } catch (e) {
    console.error('Camera access denied:', e)
    emit('close')
  }
})

onUnmounted(() => {
  if (videoTrack && torchOn.value) {
    videoTrack.applyConstraints({ advanced: [{ torch: false }] }).catch(() => {})
  }
  if (stream) {
    stream.getTracks().forEach(t => t.stop())
  }
})

function clamp(v, lo, hi) {
  return Math.min(Math.max(v, lo), hi)
}

function touchDistance(t1, t2) {
  return Math.hypot(t1.clientX - t2.clientX, t1.clientY - t2.clientY)
}

function onTouchStart(e) {
  if (e.touches.length === 2) {
    pinchStartDistance = touchDistance(e.touches[0], e.touches[1])
    pinchStartZoom = zoom.value
  }
}

function onTouchMove(e) {
  if (e.touches.length === 2 && pinchStartDistance > 0) {
    const dist = touchDistance(e.touches[0], e.touches[1])
    const scale = dist / pinchStartDistance
    const raw = pinchStartZoom * scale
    const stepped = usesHardwareZoom ? Math.round(raw / zoomStep) * zoomStep : raw
    setZoom(clamp(stepped, minZoom, maxZoom))
  }
}

function onTouchEnd() {
  pinchStartDistance = 0
}

async function setZoom(value) {
  if (value === zoom.value) return
  zoom.value = value
  if (usesHardwareZoom && videoTrack) {
    try {
      await videoTrack.applyConstraints({ advanced: [{ zoom: value }] })
    } catch (e) {
      console.error('Zoom failed:', e)
    }
  }
}

async function toggleTorch() {
  if (!videoTrack || !torchSupported.value) return
  try {
    const next = !torchOn.value
    await videoTrack.applyConstraints({ advanced: [{ torch: next }] })
    torchOn.value = next
  } catch (e) {
    console.error('Torch toggle failed:', e)
  }
}

function capture() {
  if (!videoEl.value) return

  const vw = videoEl.value.videoWidth
  const vh = videoEl.value.videoHeight
  const useCrop = !usesHardwareZoom && zoom.value > 1
  const sw = useCrop ? vw / zoom.value : vw
  const sh = useCrop ? vh / zoom.value : vh
  const sx = useCrop ? (vw - sw) / 2 : 0
  const sy = useCrop ? (vh - sh) / 2 : 0

  const canvas = document.createElement('canvas')
  canvas.width = sw
  canvas.height = sh
  const ctx = canvas.getContext('2d')
  ctx.drawImage(videoEl.value, sx, sy, sw, sh, 0, 0, sw, sh)

  const dataUrl = canvas.toDataURL('image/jpeg', 0.9)

  canvas.toBlob((blob) => {
    const file = new File([blob], `leaf-capture-${Date.now()}.jpg`, { type: 'image/jpeg' })
    emit('capture', { file, dataUrl })
  }, 'image/jpeg', 0.9)
}
</script>

<style scoped>
.camera-overlay {
  position: fixed;
  inset: 0;
  z-index: 1000;
  background: rgba(0, 0, 0, 0.9);
  display: flex;
  align-items: center;
  justify-content: center;
}

.camera-container {
  width: 100%;
  max-width: 500px;
  display: flex;
  flex-direction: column;
  align-items: center;
}

.video-wrapper {
  position: relative;
  width: 100%;
  display: flex;
  justify-content: center;
  overflow: hidden;
  border-radius: var(--radius-md);
  touch-action: none;
}

.leaf-overlay-guide {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  pointer-events: none; /* Let clicks pass through to the video if needed */
  z-index: 10;
}

.leaf-overlay-guide svg {
  width: 110%;
  max-height: 160%;
  opacity: 0.8;
  filter: drop-shadow(0px 2px 4px rgba(0,0,0,0.5));
}

.camera-video {
  width: 100%;
  max-height: 70vh;
  object-fit: cover;
  transform-origin: center center;
  transition: transform 0.05s linear;
}

.camera-controls {
  display: flex;
  align-items: center;
  justify-content: space-between;
  width: 100%;
  padding: 1.5rem 2rem;
}

.camera-btn {
  border: none;
  border-radius: 50%;
  cursor: pointer;
  font-size: 1.25rem;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: transform 0.15s;
}

.camera-btn:active {
  transform: scale(0.9);
}

.camera-capture {
  width: 64px;
  height: 64px;
  background: white;
  font-size: 1.5rem;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.3);
}

.camera-cancel {
  width: 48px;
  height: 48px;
  background: rgba(255, 255, 255, 0.15);
  color: white;
}

.camera-flash {
  width: 48px;
  height: 48px;
  background: rgba(255, 255, 255, 0.15);
  color: white;
}

.camera-flash.flash-on {
  background: #ffd54a;
}
</style>
