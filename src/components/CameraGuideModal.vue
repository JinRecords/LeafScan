<template>
  <div class="guide-overlay" @click.self="skip">
    <div class="guide-container">
      <button class="guide-close" @click="skip" aria-label="Close guide">✕</button>

      <div class="guide-page">
        <h2 class="guide-title">{{ pages[pageIndex].title }}</h2>
        <p class="guide-subtitle">{{ pages[pageIndex].subtitle }}</p>

        <div class="guide-images" :class="`cols-${pages[pageIndex].images.length}`">
          <figure
            v-for="(img, i) in pages[pageIndex].images"
            :key="i"
            class="guide-image-wrap"
            :class="img.correct ? 'is-correct' : 'is-incorrect'"
          >
            <div class="guide-image-frame">
              <img :src="img.src" :alt="img.caption" class="guide-image" />
              <span class="badge" :class="img.correct ? 'badge-correct' : 'badge-incorrect'">
                {{ img.correct ? '✓' : '✕' }}
              </span>
            </div>
            <figcaption>{{ img.caption }}</figcaption>
          </figure>
        </div>

        <p v-if="pages[pageIndex].note" class="guide-note">
          {{ pages[pageIndex].note }}
        </p>
      </div>

      <div class="guide-dots">
        <span
          v-for="(_, i) in pages"
          :key="i"
          class="dot"
          :class="{ active: i === pageIndex }"
        ></span>
      </div>

      <div class="guide-controls">
        <button
          class="btn btn-outline"
          @click="prev"
          :disabled="pageIndex === 0"
        >
          Back
        </button>
        <button class="btn btn-primary" @click="next">
          {{ pageIndex === pages.length - 1 ? 'Got it' : 'Next' }}
        </button>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref } from 'vue'

const emit = defineEmits(['done'])

const pages = [
  {
    title: 'Single leaf only',
    subtitle: 'Capture one leaf, not a cluster.',
    images: [
      {
        src: '/guide/Single_leaf_Incorrect.jpg',
        caption: 'Multiple leaves',
        correct: false,
      },
      {
        src: '/guide/leaf_correct.jpg',
        caption: 'One leaf in frame',
        correct: true,
      },
    ],
  },
  {
    title: 'Keep it in focus',
    subtitle: 'Hold steady so the leaf is sharp.',
    images: [
      {
        src: '/guide/blur_leaf_incorrect.jpg',
        caption: 'Blurry',
        correct: false,
      },
      {
        src: '/guide/leaf_correct.jpg',
        caption: 'Sharp focus',
        correct: true,
      },
    ],
  },
  {
    title: 'Use proper lighting',
    subtitle: 'Avoid scenes that are too dark or washed out.',
    images: [
      {
        src: '/guide/light_leaf_toodark_incorrect.jpg',
        caption: 'Too dark',
        correct: false,
      },
      {
        src: '/guide/leaf_correct.jpg',
        caption: 'Well lit',
        correct: true,
      },
      {
        src: '/guide/light_leaf_overexpose_incorrect.jpg',
        caption: 'Overexposed',
        correct: false,
      },
    ],
    note: 'Tip: if the scene is dim, tap the flash icon in the camera to turn on the torch.',
  },
]

const pageIndex = ref(0)

function next() {
  if (pageIndex.value < pages.length - 1) {
    pageIndex.value++
  } else {
    emit('done')
  }
}

function prev() {
  if (pageIndex.value > 0) pageIndex.value--
}

function skip() {
  emit('done')
}
</script>

<style scoped>
.guide-overlay {
  position: fixed;
  inset: 0;
  z-index: 1100;
  background: rgba(0, 0, 0, 0.65);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 1rem;
}

.guide-container {
  position: relative;
  background: var(--color-surface);
  border-radius: var(--radius-lg);
  width: 100%;
  max-width: 520px;
  padding: 1.5rem 1.25rem 1.25rem;
  box-shadow: 0 12px 40px rgba(0, 0, 0, 0.25);
  animation: guideIn 0.25s ease-out;
}

@keyframes guideIn {
  from { opacity: 0; transform: translateY(12px) scale(0.98); }
  to { opacity: 1; transform: translateY(0) scale(1); }
}

.guide-close {
  position: absolute;
  top: 8px;
  right: 10px;
  background: transparent;
  border: none;
  font-size: 1.1rem;
  color: var(--color-text-muted);
  cursor: pointer;
  padding: 0.25rem 0.5rem;
  line-height: 1;
}

.guide-close:hover {
  color: var(--color-text);
}

.guide-title {
  font-size: 1.25rem;
  font-weight: 700;
  color: var(--color-primary);
  text-align: center;
  margin-bottom: 0.25rem;
}

.guide-subtitle {
  font-size: 0.9rem;
  color: var(--color-text-muted);
  text-align: center;
  margin-bottom: 1rem;
}

.guide-images {
  display: grid;
  gap: 0.6rem;
  margin-bottom: 0.75rem;
}

.guide-images.cols-2 { grid-template-columns: 1fr 1fr; }
.guide-images.cols-3 { grid-template-columns: 1fr 1fr 1fr; }

.guide-image-wrap {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 0.4rem;
}

.guide-image-frame {
  position: relative;
  width: 100%;
  aspect-ratio: 1 / 1;
  border-radius: var(--radius-md);
  overflow: hidden;
  border: 3px solid transparent;
}

.is-correct .guide-image-frame { border-color: #2d6a2e; }
.is-incorrect .guide-image-frame { border-color: #c0392b; }

.guide-image {
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.badge {
  position: absolute;
  top: 6px;
  right: 6px;
  width: 24px;
  height: 24px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 0.8rem;
  font-weight: 700;
  color: white;
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.25);
}

.badge-correct { background: #2d6a2e; }
.badge-incorrect { background: #c0392b; }

figcaption {
  font-size: 0.78rem;
  color: var(--color-text-muted);
  text-align: center;
}

.guide-note {
  font-size: 0.82rem;
  background: var(--color-primary-light);
  color: var(--color-primary-dark);
  padding: 0.6rem 0.8rem;
  border-radius: var(--radius-sm);
  margin-bottom: 0.5rem;
  text-align: center;
}

.guide-dots {
  display: flex;
  justify-content: center;
  gap: 6px;
  margin: 0.6rem 0 1rem;
}

.dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--color-border);
  transition: background 0.2s, transform 0.2s;
}

.dot.active {
  background: var(--color-primary);
  transform: scale(1.2);
}

.guide-controls {
  display: flex;
  gap: 0.75rem;
  justify-content: space-between;
}

.guide-controls .btn {
  flex: 1;
  padding: 0.6rem 1rem;
}

@media (max-width: 380px) {
  .guide-images.cols-3 { gap: 0.35rem; }
  figcaption { font-size: 0.7rem; }
}
</style>
