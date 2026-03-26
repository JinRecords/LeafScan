<template>
  <div class="landing">
    <div class="landing-content">
      <h1 class="landing-welcome">WELCOME TO</h1>

      <div class="landing-logo">
        <img src="../assets/logo.svg" alt="LeafScan Logo" />
      </div>

      <h2 class="landing-brand">LEAFSCAN</h2>
      <p class="landing-tagline">Smart Plant Disease ID</p>

      <div class="landing-actions">
        <router-link to="/login" class="btn btn-outline">Sign in</router-link>
        <router-link to="/register" class="btn btn-primary">Register</router-link>
      </div>
    </div>
  </div>
</template>

<script setup>
</script>

<style scoped>
.landing {
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: calc(100vh - var(--header-height));
  padding: 2rem 1.5rem;
}

.landing-content {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  max-width: 400px;
  width: 100%;
}

.landing-welcome {
  font-size: 1.5rem;
  font-weight: 700;
  color: var(--color-primary);
  letter-spacing: 0.04em;
  margin-bottom: 1.5rem;
}

.landing-logo {
  width: 180px;
  height: 180px;
  margin-bottom: 1.25rem;
  animation: fadeInUp 0.6s ease-out;
}

.landing-logo img {
  width: 100%;
  height: 100%;
  object-fit: contain;
}

.landing-brand {
  font-size: 2rem;
  font-weight: 800;
  color: var(--color-primary-dark);
  letter-spacing: 0.08em;
  margin-bottom: 0.25rem;
}

.landing-tagline {
  font-size: 1rem;
  color: var(--color-primary);
  font-weight: 500;
  margin-bottom: 2.5rem;
}

.landing-actions {
  display: flex;
  gap: 1rem;
  width: 100%;
}

.landing-actions .btn {
  flex: 1;
}

@keyframes fadeInUp {
  from {
    opacity: 0;
    transform: translateY(20px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}
</style>
