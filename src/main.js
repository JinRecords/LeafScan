import { createApp } from 'vue'
import { createPinia } from 'pinia'
import App from './App.vue'
import router from './router'
import { useAuthStore } from './stores/auth'
import './style.css'

const app = createApp(App)
const pinia = createPinia()

app.use(pinia)
app.use(router)

// Drop the forgeable session blob from older builds — auth state is now
// owned by Firebase Auth.
try { sessionStorage.removeItem('leafscan_user') } catch {}

const authStore = useAuthStore()
authStore.init()

app.mount('#app')
