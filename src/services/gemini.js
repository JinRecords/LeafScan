import { getAI, getGenerativeModel, VertexAIBackend } from 'firebase/ai'
import app from '../firebase'

const MODEL = import.meta.env.VITE_GEMINI_MODEL || 'gemini-2.5-flash-lite'
const LOCATION = import.meta.env.VITE_VERTEX_LOCATION || 'global'

const ai = getAI(app, { backend: new VertexAIBackend(LOCATION) })
const model = getGenerativeModel(ai, { model: MODEL })

export function isHealthy(diseaseLabel) {
    if (!diseaseLabel) return false
    return /healthy/i.test(diseaseLabel)
}

export function buildPrompt(plantLabel, diseaseLabel) {
    return `You are a Plant Pathologist, you are required to provide these concise key points in this particular order: What is the disease (Appearence, how it spread, how dangerous it is), Causes (what causes the disease/illness) and How to cure it (clear, concise steps to stop it from spreading/cure it). Everything should be within 100 words. The plant is ${plantLabel} and the disease is ${diseaseLabel}.`
}

/**
 * Stream a Vertex AI Gemini response one chunk at a time.
 * Yields incremental text via async iterator.
 */
export async function* streamRecommendation(plantLabel, diseaseLabel) {
    const result = await model.generateContentStream(
        buildPrompt(plantLabel, diseaseLabel)
    )
    for await (const chunk of result.stream) {
        const text = chunk.text()
        if (text) yield text
    }
}
