import { createRouter, createWebHistory } from 'vue-router'

import LandingPage from '../views/LandingPage.vue'
import AuthPage from '../views/AuthPage.vue'
import HomePage from '../views/HomePage.vue'
import HistoryPage from '../views/HistoryPage.vue'
import HistoryDetailPage from '../views/HistoryDetailPage.vue'
import { useAuthStore } from '../stores/auth'

const routes = [
    {
        path: '/',
        name: 'Landing',
        component: LandingPage,
        meta: { guestOnly: true }
    },
    {
        path: '/login',
        name: 'Login',
        component: AuthPage,
        meta: { guestOnly: true }
    },
    // Registration disabled — redirect to login
    {
        path: '/register',
        redirect: '/login'
    },
    {
        path: '/home',
        name: 'Home',
        component: HomePage,
        meta: { requiresAuth: true }
    },
    {
        path: '/history',
        name: 'History',
        component: HistoryPage,
        meta: { requiresAuth: true }
    },
    {
        path: '/history/:id',
        name: 'HistoryDetail',
        component: HistoryDetailPage,
        meta: { requiresAuth: true }
    }
]

const router = createRouter({
    history: createWebHistory(),
    routes
})

function waitForAuthReady(authStore) {
    if (authStore.ready) return Promise.resolve()
    return new Promise((resolve) => {
        const stop = setInterval(() => {
            if (authStore.ready) {
                clearInterval(stop)
                resolve()
            }
        }, 20)
    })
}

router.beforeEach(async (to) => {
    const authStore = useAuthStore()
    await waitForAuthReady(authStore)

    if (to.meta.requiresAuth && !authStore.isLoggedIn) {
        return { name: 'Login' }
    }
    if (to.meta.guestOnly && authStore.isLoggedIn) {
        return { name: 'Home' }
    }
})

export default router
