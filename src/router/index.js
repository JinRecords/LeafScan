import { createRouter, createWebHistory } from 'vue-router'

import LandingPage from '../views/LandingPage.vue'
import AuthPage from '../views/AuthPage.vue'
import HomePage from '../views/HomePage.vue'
import HistoryPage from '../views/HistoryPage.vue'
import HistoryDetailPage from '../views/HistoryDetailPage.vue'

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
    {
        path: '/register',
        name: 'Register',
        component: AuthPage,
        meta: { guestOnly: true }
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

router.beforeEach((to) => {
    const storedUser = sessionStorage.getItem('leafscan_user')
    const isLoggedIn = !!storedUser

    if (to.meta.requiresAuth && !isLoggedIn) {
        return { name: 'Login' }
    }
    if (to.meta.guestOnly && isLoggedIn) {
        return { name: 'Home' }
    }
})

export default router
