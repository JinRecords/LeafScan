export const GREEN_THRESHOLD = 0.10

const cache = new Map()

export async function computeGreenFraction(src) {
    if (!src) return null
    if (cache.has(src)) return cache.get(src)

    let fraction = null
    try {
        const img = await loadImage(src)
        const maxDim = 256
        const scale = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight))
        const w = Math.max(1, Math.round(img.naturalWidth * scale))
        const h = Math.max(1, Math.round(img.naturalHeight * scale))
        const canvas = document.createElement('canvas')
        canvas.width = w
        canvas.height = h
        const ctx = canvas.getContext('2d', { willReadFrequently: true })
        ctx.drawImage(img, 0, 0, w, h)
        const { data } = ctx.getImageData(0, 0, w, h)
        const total = w * h
        let greenCount = 0
        for (let i = 0; i < data.length; i += 4) {
            if (isGreenPixel(data[i], data[i + 1], data[i + 2], data[i + 3])) greenCount++
        }
        fraction = total > 0 ? greenCount / total : 0
    } catch (e) {
        // CORS / decode failure: leave as null so callers fall back to existing behavior
        fraction = null
    }

    cache.set(src, fraction)
    return fraction
}

export function isLowGreen(fraction) {
    return fraction != null && fraction < GREEN_THRESHOLD
}

function isGreenPixel(r, g, b, a) {
    if (a < 128) return false
    const max = Math.max(r, g, b)
    if (max < 25) return false
    const min = Math.min(r, g, b)
    const delta = max - min
    if (delta < 10) return false
    if (g < r || g < b) return false
    const s = delta / max
    if (s < 0.08) return false
    let h
    if (max === r) h = ((g - b) / delta) % 6
    else if (max === g) h = (b - r) / delta + 2
    else h = (r - g) / delta + 4
    h *= 60
    if (h < 0) h += 360
    return h >= 50 && h <= 180
}

function loadImage(src) {
    return new Promise((resolve, reject) => {
        const img = new Image()
        img.crossOrigin = 'anonymous'
        const timer = setTimeout(() => {
            img.src = ''
            reject(new Error('image load timeout'))
        }, 5000)
        img.onload = () => { clearTimeout(timer); resolve(img) }
        img.onerror = (e) => { clearTimeout(timer); reject(e) }
        img.src = src
    })
}
