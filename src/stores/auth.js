import { defineStore } from 'pinia'
import { ref, computed } from 'vue'
import { ref as dbRef, get, set, child } from 'firebase/database'
import { db } from '../firebase'

/**
 * Hash a password using SHA-256 via the Web Crypto API.
 * Returns a hex string.
 */
async function hashPassword(password) {
    const encoder = new TextEncoder()
    const data = encoder.encode(password)
    const hashBuffer = await crypto.subtle.digest('SHA-256', data)
    const hashArray = Array.from(new Uint8Array(hashBuffer))
    return hashArray.map(b => b.toString(16).padStart(2, '0')).join('')
}

/**
 * Sanitize a username to be a valid Firebase RTDB key.
 * Firebase keys cannot contain . # $ [ ] /
 */
function sanitizeKey(username) {
    return username
        .toLowerCase()
        .replace(/[.#$\[\]/]/g, '_')
}

export const useAuthStore = defineStore('auth', () => {
    // Persist session in sessionStorage
    const storedUser = sessionStorage.getItem('leafscan_user')
    const user = ref(storedUser ? JSON.parse(storedUser) : null)
    const loading = ref(false)
    const error = ref(null)

    const isLoggedIn = computed(() => !!user.value)
    const uid = computed(() => user.value?.uid || null)
    const username = computed(() => user.value?.username || null)

    function init() {
        // Session is restored from sessionStorage in the ref initialization above
    }

    /**
     * Register a new user.
     * Stores { username, password (SHA-256 hash), createdAt } under /users/{key}
     */
    async function register(usernameInput, password) {
        error.value = null
        loading.value = true

        try {
            const key = sanitizeKey(usernameInput)

            // Check if username already exists
            const snapshot = await get(child(dbRef(db), `users/${key}`))
            if (snapshot.exists()) {
                throw new Error('Username already taken. Please choose another.')
            }

            const hashedPwd = await hashPassword(password)

            await set(dbRef(db, `users/${key}`), {
                username: usernameInput,
                password: hashedPwd,
                createdAt: new Date().toISOString()
            })

            // Auto-login after registration
            const userData = { uid: key, username: usernameInput }
            user.value = userData
            sessionStorage.setItem('leafscan_user', JSON.stringify(userData))
        } catch (e) {
            error.value = e.message
            throw e
        } finally {
            loading.value = false
        }
    }

    /**
     * Login — look up user in RTDB, compare hashed password.
     */
    async function login(usernameInput, password) {
        error.value = null
        loading.value = true

        try {
            const key = sanitizeKey(usernameInput)
            const snapshot = await get(child(dbRef(db), `users/${key}`))

            if (!snapshot.exists()) {
                throw new Error('User not found. Please register first.')
            }

            const stored = snapshot.val()
            const hashedPwd = await hashPassword(password)

            if (stored.password !== hashedPwd) {
                throw new Error('Incorrect password.')
            }

            const userData = { uid: key, username: stored.username }
            user.value = userData
            sessionStorage.setItem('leafscan_user', JSON.stringify(userData))
        } catch (e) {
            error.value = e.message
            throw e
        } finally {
            loading.value = false
        }
    }

    async function logout() {
        user.value = null
        sessionStorage.removeItem('leafscan_user')
    }

    return { user, loading, error, isLoggedIn, uid, username, init, login, register, logout }
})
