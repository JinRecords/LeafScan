import axios from 'axios'

const BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8080'

const api = axios.create({
    baseURL: BASE_URL,
    timeout: 300000 // 5 min — model inference can be slow
})

/**
 * Send a leaf image for disease prediction.
 * Sends JSON matching the API spec (not FormData).
 *
 * @param {string} imageUrl — Firebase Storage download URL
 * @param {string} filename — e.g. "jin-a1b2c3d4...p6.jpg"
 * @returns {{ filename, timestamp, plant: { label, confidence, top_k }, disease: { label, confidence, top_k } }}
 */
export async function analyzeLeaf(imageUrl, filename) {
    const { data } = await api.post('/predict', {
        image_url: imageUrl,
        filename: filename,
        timestamp: new Date().toISOString()
    })
    return data
}
