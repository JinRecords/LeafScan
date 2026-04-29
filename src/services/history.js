import { ref as dbRef, push, get, child, remove, set } from 'firebase/database'
import { ref as storageRef, uploadBytes, getDownloadURL, deleteObject } from 'firebase/storage'
import { db, storage } from '../firebase'

/**
 * Generate a random 32-character alphanumeric string.
 */
function randomId(length = 32) {
    const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
    let result = ''
    const array = new Uint8Array(length)
    crypto.getRandomValues(array)
    for (let i = 0; i < length; i++) {
        result += chars[array[i] % chars.length]
    }
    return result
}

/**
 * Generate a filename in the spec format: username-Random32AlphaNum.ext
 * @param {string} username
 * @param {string} originalName — original file name (for extension)
 * @returns {string}
 */
export function generateFilename(username, originalName) {
    const ext = originalName?.split('.').pop() || 'jpg'
    return `${username}-${randomId()}.${ext}`
}

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024
const ALLOWED_MIME = new Set(['image/jpeg', 'image/png', 'image/webp'])

/**
 * Upload an image file to Firebase Storage at scans/{userKey}/{filename}.
 *
 * @param {string} userKey — sanitized username (email local-part), used as the folder
 * @param {string} filename
 * @param {File} file
 * @returns {string} the download URL
 */
export async function uploadImageToStorage(userKey, filename, file) {
    if (!userKey) throw new Error('Not authenticated.')
    if (!file) throw new Error('No file provided.')
    if (file.size > MAX_UPLOAD_BYTES) throw new Error('Image too large (max 10MB).')
    if (!ALLOWED_MIME.has(file.type)) throw new Error('Unsupported image type.')

    const path = `scans/${userKey}/${filename}`
    const fileRef = storageRef(storage, path)

    await uploadBytes(fileRef, file, { contentType: file.type })
    return getDownloadURL(fileRef)
}

/**
 * Save a scan result to Firebase Realtime Database.
 *
 * @param {string} userId
 * @param {object} scanData — { filename, imageUrl, plant: {...}, disease: {...}, timestamp }
 * @returns {string} the new scan key
 */
export async function saveScan(userId, scanData) {
    const scansRef = dbRef(db, `users/${userId}/scans`)
    const newRef = await push(scansRef, {
        ...scanData,
        createdAt: new Date().toISOString()
    })
    return newRef.key
}

/**
 * Get all scans for a user, sorted newest-first.
 * @param {string} userId
 * @returns {Array}
 */
export async function getScans(userId) {
    const snapshot = await get(child(dbRef(db), `users/${userId}/scans`))
    if (!snapshot.exists()) return []

    const data = snapshot.val()
    return Object.entries(data)
        .map(([id, val]) => ({ id, ...val }))
        .sort((a, b) => new Date(b.createdAt) - new Date(a.createdAt))
}

/**
 * Get a single scan by ID.
 * @param {string} userId
 * @param {string} scanId
 */
export async function getScan(userId, scanId) {
    const snapshot = await get(child(dbRef(db), `users/${userId}/scans/${scanId}`))
    if (!snapshot.exists()) return null
    return { id: scanId, ...snapshot.val() }
}

/**
 * Save (or replace) the AI recommendation for a scan.
 * @param {string} userId
 * @param {string} scanId
 * @param {string} text — the full Gemini output
 */
export async function saveAiRecommendation(userId, scanId, text) {
    await set(dbRef(db, `users/${userId}/scans/${scanId}/aiRecommendation`), {
        text,
        generatedAt: new Date().toISOString()
    })
}

/**
 * Delete a scan: remove from RTDB and delete image from Storage.
 * Tries the new scoped path (scans/{userId}/{filename}) first, then the
 * legacy flat path (scans/{filename}).
 *
 * @param {string} userId
 * @param {string} scanId
 * @param {string} filename
 */
export async function deleteScan(userId, scanId, filename) {
    await remove(dbRef(db, `users/${userId}/scans/${scanId}`))

    if (!filename) return

    const candidates = [`scans/${userId}/${filename}`, `scans/${filename}`]
    for (const path of candidates) {
        try {
            await deleteObject(storageRef(storage, path))
            return
        } catch (e) {
            if (e?.code !== 'storage/object-not-found') {
                console.warn(`Could not delete ${path}:`, e)
            }
        }
    }
}
