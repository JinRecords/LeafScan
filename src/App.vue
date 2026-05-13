<template>
  <div id="app">
    <AppHeader />
    <main>
      <router-view />
    </main>
    <div class="version-badge" @click="handleVersionClick">V3.0</div>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import AppHeader from './components/AppHeader.vue'

const clickCount = ref(0)
let clickTimer = null

function handleVersionClick() {
  clickCount.value++

  if (clickTimer) clearTimeout(clickTimer)

  if (clickCount.value >= 3) {
    clickCount.value = 0
    alert('Waking up server...')

    const baseUrl = import.meta.env.VITE_API_BASE_URL
    if (baseUrl) {
      fetch(`${baseUrl}/health`)
        .then(res => {
          if (res.ok) alert('Server is online!')
        })
        .catch(() => {
          // Silent or optional error handling
        })
    }
    return
  }

  clickTimer = setTimeout(() => {
    if (clickCount.value === 2) {
      localStorage.removeItem('leafscan:cameraGuideSeen')
      alert('Camera tutorial reset — it will show next time you open the camera.')
    }
    clickCount.value = 0
  }, 500)
}
</script>

<style scoped>
main {
  min-height: calc(100vh - var(--header-height));
}

.version-badge {
  position: fixed;
  bottom: 8px;
  right: 12px;
  font-size: 10px;
  color: #888;
  cursor: pointer;
  user-select: none;
  z-index: 1000;
}
</style>
