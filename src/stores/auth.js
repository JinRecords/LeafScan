import { defineStore } from 'pinia'
import { ref, computed } from 'vue'
import {
    onAuthStateChanged,
    signInWithEmailAndPassword,
    createUserWithEmailAndPassword,
    signOut
} from 'firebase/auth'
import { ref as dbRef, get, child, remove } from 'firebase/database'
import { auth, db } from '../firebase'

const EMAIL_DOMAIN = 'leafscan.app'

/**
 * Sanitize a username to be a valid Firebase RTDB key AND a valid email local-part.
 * Firebase RTDB keys cannot contain . # $ [ ] /
 * Email local-parts must avoid most special chars, so we are conservative here.
 */
function sanitizeKey(username) {
    return username
        .toLowerCase()
        .trim()
        .replace(/[^a-z0-9_]/g, '_')
}

function usernameToEmail(username) {
    return `${sanitizeKey(username)}@${EMAIL_DOMAIN}`
}

function wakeServer() {
    const baseUrl = import.meta.env.VITE_API_BASE_URL
    if (!baseUrl) return
    fetch(`${baseUrl}/health`, { cache: 'no-store' }).catch(() => {})
}

/**
 * SHA-256 hex — only used for one-time migration check against the legacy
 * unsalted hash stored in RTDB by older versions of this app.
 */
async function legacyHash(password) {
    const data = new TextEncoder().encode(password)
    const buf = await crypto.subtle.digest('SHA-256', data)
    return Array.from(new Uint8Array(buf))
        .map(b => b.toString(16).padStart(2, '0'))
        .join('')
}

export const useAuthStore = defineStore('auth', () => {
    const user = ref(null)
    const loading = ref(false)
    const ready = ref(false)
    const error = ref(null)

    const isLoggedIn = computed(() => !!user.value)
    const uid = computed(() => user.value?.uid || null)
    const username = computed(() => user.value?.username || null)

    function setUserFromFirebase(fbUser) {
        if (!fbUser) {
            user.value = null
            return
        }
        const local = (fbUser.email || '').split('@')[0]
        user.value = {
            uid: local,
            email: fbUser.email,
            username: local
        }
    }

    function init() {
        onAuthStateChanged(auth, (fbUser) => {
            setUserFromFirebase(fbUser)
            ready.value = true
        })
    }

    /**
     * Login flow:
     *   1. Try Firebase Auth signIn directly.
     *   2. If user not found, fall back to legacy RTDB hash check; on success,
     *      migrate the user into Firebase Auth and delete the stored hash.
     */
    async function login(usernameInput, password) {
        error.value = null
        loading.value = true

        try {
            const email = usernameToEmail(usernameInput)

            try {
                await signInWithEmailAndPassword(auth, email, password)
                wakeServer()
                return
            } catch (e) {
                if (e.code !== 'auth/user-not-found' && e.code !== 'auth/invalid-credential') throw e
                // Fall through to legacy migration check
            }

            const key = sanitizeKey(usernameInput)
            const snap = await get(child(dbRef(db), `users/${key}`))
            if (!snap.exists()) throw new Error('User not found.')

            const stored = snap.val() || {}
            if (!stored.password) throw new Error('Incorrect password.')

            const supplied = await legacyHash(password)
            if (supplied !== stored.password) throw new Error('Incorrect password.')

            // Legacy creds verified — create the Firebase Auth account and
            // remove the legacy hash so it can never be used again.
            await createUserWithEmailAndPassword(auth, email, password)
            wakeServer()
            try {
                await remove(dbRef(db, `users/${key}/password`))
            } catch {
                // Best-effort cleanup; rules may now block this if write requires
                // the old open access. Not critical — the hash is dead either way
                // because future logins go through Firebase Auth.
            }
        } catch (e) {
            const msg = e?.code === 'auth/wrong-password'
                || e?.code === 'auth/invalid-credential'
                ? 'Incorrect password.'
                : (e.message || 'Login failed.')
            error.value = msg
            throw new Error(msg)
        } finally {
            loading.value = false
        }
    }

    /**
     * Registration: create a Firebase Auth account.
     * Currently unused — the route is disabled — but kept for completeness.
     */
    async function register(usernameInput, password) {
        error.value = null
        loading.value = true
        try {
            const email = usernameToEmail(usernameInput)
            await createUserWithEmailAndPassword(auth, email, password)
        } catch (e) {
            error.value = e.message || 'Registration failed.'
            throw e
        } finally {
            loading.value = false
        }
    }

    async function logout() {
        await signOut(auth)
    }

    return {
        user, loading, ready, error,
        isLoggedIn, uid, username,
        init, login, register, logout
    }
})
