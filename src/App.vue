<template>
  <div id="app">
    <AppHeader />
    <main>
      <router-view />
    </main>
    <div class="version-badge" @click="handleVersionClick">V2.0</div>
  </div>
</template>

<script setup>
import { ref, onMounted, onUnmounted } from 'vue'
import AppHeader from './components/AppHeader.vue'

const clickCount = ref(0)
let clickTimer = null
let keepAliveTimer = null

const KEEP_ALIVE_INTERVAL_MS = 30_000

function pingServer() {
  const baseUrl = import.meta.env.VITE_API_BASE_URL
  if (!baseUrl) return
  fetch(`${baseUrl}/health`, { cache: 'no-store' }).catch(() => {})
}

onMounted(() => {
  pingServer()
  keepAliveTimer = setInterval(pingServer, KEEP_ALIVE_INTERVAL_MS)
})

onUnmounted(() => {
  if (keepAliveTimer) {
    clearInterval(keepAliveTimer)
    keepAliveTimer = null
  }
})

function handleVersionClick() {
  clickCount.value++
  
  if (clickTimer) clearTimeout(clickTimer)
  
  clickTimer = setTimeout(() => {
    clickCount.value = 0
  }, 2000)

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
  }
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
