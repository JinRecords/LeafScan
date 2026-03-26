<template>
  <div id="app">
    <AppHeader />
    <main>
      <router-view />
    </main>
    <div class="version-badge">V0.1</div>
  </div>
</template>

<script setup>
import AppHeader from './components/AppHeader.vue'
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
  pointer-events: none;
  z-index: 1000;
}
</style>
