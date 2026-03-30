import { ref as dbRef, push, get, child, remove } from 'firebase/database'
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

/**
 * Upload an image file to Firebase Storage.
 * Uses the spec filename format.
 *
 * @param {string} filename — e.g. "jin-a1b2c3...p6.jpg"
 * @param {File} file — the image file
 * @returns {string} the download URL
 */
export async function uploadImageToStorage(filename, file) {
    const path = `scans/${filename}`
    const fileRef = storageRef(storage, path)

    await uploadBytes(fileRef, file)
    const downloadURL = await getDownloadURL(fileRef)
    return downloadURL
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
 * Delete a scan: remove from RTDB and delete image from Storage.
 * @param {string} userId
 * @param {string} scanId
 * @param {string} filename — the storage filename (e.g. "jin-abc123.jpg")
 */
export async function deleteScan(userId, scanId, filename) {
    // Remove from RTDB
    await remove(dbRef(db, `users/${userId}/scans/${scanId}`))

    // Delete image from Storage
    if (filename) {
        try {
            const fileRef = storageRef(storage, `scans/${filename}`)
            await deleteObject(fileRef)
        } catch (e) {
            console.warn('Could not delete image from storage:', e)
        }
    }
}
