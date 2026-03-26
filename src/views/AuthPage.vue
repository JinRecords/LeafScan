<template>
  <div class="auth-page">
    <div class="auth-card">
      <h1 class="auth-title">{{ isRegister ? 'Register' : 'Sign in' }}</h1>

      <form @submit.prevent="handleSubmit" class="auth-form">
        <div class="form-group">
          <label for="username">Username</label>
          <input
            id="username"
            v-model="username"
            type="text"
            placeholder="foobar"
            required
            autocomplete="username"
          />
        </div>

        <div class="form-group">
          <label for="password">Password</label>
          <input
            id="password"
            v-model="password"
            type="password"
            placeholder="••••••"
            required
            autocomplete="current-password"
          />
        </div>

        <p v-if="errorMsg" class="auth-error">{{ errorMsg }}</p>

        <button type="submit" class="btn btn-primary btn-full" :disabled="submitting">
          {{ submitting ? 'Please wait...' : (isRegister ? 'Register' : 'Sign in') }}
        </button>
      </form>

      <p class="auth-toggle">
        {{ isRegister ? 'Already have an account?' : "Don't have an account?" }}
        <router-link :to="isRegister ? '/login' : '/register'">
          {{ isRegister ? 'Sign in' : 'Register' }}
        </router-link>
      </p>
    </div>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useAuthStore } from '../stores/auth'

const route = useRoute()
const router = useRouter()
const authStore = useAuthStore()

const username = ref('')
const password = ref('')
const errorMsg = ref('')
const submitting = ref(false)

const isRegister = computed(() => route.name === 'Register')

async function handleSubmit() {
  errorMsg.value = ''
  submitting.value = true
  try {
    if (isRegister.value) {
      await authStore.register(username.value, password.value)
    } else {
      await authStore.login(username.value, password.value)
    }
    router.push('/home')
  } catch (e) {
    errorMsg.value = e.message || 'Something went wrong'
  } finally {
    submitting.value = false
  }
}
</script>

<style scoped>
.auth-page {
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: calc(100vh - var(--header-height));
  padding: 2rem 1.5rem;
}

.auth-card {
  background: var(--color-surface);
  border-radius: var(--radius-lg);
  box-shadow: var(--shadow-card);
  padding: 2.5rem 2rem;
  width: 100%;
  max-width: 400px;
  animation: fadeInUp 0.4s ease-out;
}

.auth-title {
  font-size: 1.5rem;
  font-weight: 700;
  color: var(--color-primary);
  text-align: center;
  margin-bottom: 2rem;
}

.auth-form {
  display: flex;
  flex-direction: column;
  gap: 1.25rem;
}

.form-group {
  display: flex;
  flex-direction: column;
  gap: 0.4rem;
}

.form-group label {
  font-size: 0.9rem;
  font-weight: 600;
  color: var(--color-text);
}

.form-group input {
  padding: 0.75rem 1rem;
  border: 1.5px solid var(--color-border);
  border-radius: var(--radius-md);
  font-size: 1rem;
  background: var(--color-bg);
  color: var(--color-text);
  transition: border-color 0.2s;
}

.form-group input:focus {
  outline: none;
  border-color: var(--color-primary);
}

.auth-error {
  color: #c0392b;
  font-size: 0.85rem;
  text-align: center;
}

.auth-toggle {
  margin-top: 1.25rem;
  text-align: center;
  font-size: 0.85rem;
  color: var(--color-text-muted);
}

.auth-toggle a {
  color: var(--color-primary);
  font-weight: 600;
  text-decoration: none;
}

@keyframes fadeInUp {
  from {
    opacity: 0;
    transform: translateY(16px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}
</style>
