import { ref as dbRef, push, get, child } from 'firebase/database'
import { ref as storageRef, uploadBytes, getDownloadURL } from 'firebase/storage'
import { db, storage } from '../firebase'

/**
 * Upload an image file to Firebase Storage.
 * @param {string} userId
 * @param {File} file — the image file
 * @returns {string} the download URL
 */
export async function uploadImageToStorage(userId, file) {
    const timestamp = Date.now()
    const ext = file.name?.split('.').pop() || 'jpg'
    const path = `scans/${userId}/${timestamp}.${ext}`
    const fileRef = storageRef(storage, path)

    await uploadBytes(fileRef, file)
    const downloadURL = await getDownloadURL(fileRef)
    return downloadURL
}

/**
 * Save a scan result to Firebase Realtime Database.
 * @param {string} userId
 * @param {{ disease: string, confidence: number, uncertainty: number, imageUrl: string, recommendations?: string }} scanData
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
 * @returns {Array<{ id: string, disease: string, confidence: number, uncertainty: number, imageUrl: string, createdAt: string }>}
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
