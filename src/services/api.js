import axios from 'axios'

const BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'

const api = axios.create({
    baseURL: BASE_URL,
    timeout: 300000 // 5 min — model inference can be slow
})

/**
 * Upload a leaf image for disease prediction.
 * @param {File} file — the image file
 * @returns {{ disease: string, confidence: number, uncertainty: number }}
 */
export async function uploadImage(file) {
    const formData = new FormData()
    formData.append('file', file)

    const { data } = await api.post('/api/predict', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
    })
    return data
}

/**
 * Fetch treatment recommendations from the Gemini-backed endpoint.
 * @param {string} disease — the detected disease name
 * @returns {{ recommendations: string }}
 */
export async function getTreatment(disease) {
    const { data } = await api.get('/api/treatment', {
        params: { disease }
    })
    return data
}
