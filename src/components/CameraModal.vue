<template>
  <div class="camera-overlay" @click.self="$emit('close')">
    <div class="camera-container">
      <div class="video-wrapper">
        <video ref="videoEl" autoplay playsinline class="camera-video"></video>
        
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
        <button class="camera-btn camera-capture" @click="capture">📷</button>
        <div style="width: 48px;"></div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted, onUnmounted } from 'vue'

const emit = defineEmits(['capture', 'close'])
const videoEl = ref(null)
let stream = null

onMounted(async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 960 } }
    })
    if (videoEl.value) {
      videoEl.value.srcObject = stream
    }
  } catch (e) {
    console.error('Camera access denied:', e)
    emit('close')
  }
})

onUnmounted(() => {
  if (stream) {
    stream.getTracks().forEach(t => t.stop())
  }
})

function capture() {
  if (!videoEl.value) return

  const canvas = document.createElement('canvas')
  canvas.width = videoEl.value.videoWidth
  canvas.height = videoEl.value.videoHeight
  const ctx = canvas.getContext('2d')
  ctx.drawImage(videoEl.value, 0, 0)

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
  width: 55%;
  max-height: 80%;
  opacity: 0.8;
  filter: drop-shadow(0px 2px 4px rgba(0,0,0,0.5));
}

.camera-video {
  width: 100%;
  max-height: 70vh;
  border-radius: var(--radius-md);
  object-fit: cover;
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
</style>
