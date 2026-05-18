import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { dirname, resolve } from 'node:path'
import admin from 'firebase-admin'

const __dirname = dirname(fileURLToPath(import.meta.url))
const serviceAccount = JSON.parse(
    readFileSync(resolve(__dirname, '../service-account.json'), 'utf8')
)

const EMAIL_DOMAIN = 'leafscan.app'

function sanitizeKey(username) {
    return username.toLowerCase().trim().replace(/[^a-z0-9_]/g, '_')
}

function usernameToEmail(username) {
    return `${sanitizeKey(username)}@${EMAIL_DOMAIN}`
}

const username = process.argv[2] || 'Monash'
const password = process.argv[3] || 'Demo@Monash'
const email = usernameToEmail(username)

admin.initializeApp({ credential: admin.credential.cert(serviceAccount) })

try {
    const user = await admin.auth().createUser({ email, password })
    console.log(`Created account: ${username} (${email}) — uid=${user.uid}`)
} catch (e) {
    if (e.code === 'auth/email-already-exists') {
        const existing = await admin.auth().getUserByEmail(email)
        await admin.auth().updateUser(existing.uid, { password })
        console.log(`Account already existed for ${username} (${email}); password reset.`)
    } else {
        console.error('Failed to create account:', e.message)
        process.exitCode = 1
    }
} finally {
    await admin.app().delete()
}
