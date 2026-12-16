<template>
  <n-config-provider :theme="isDark ? darkTheme : null">
    <n-global-style />
    <n-message-provider>
      <div class="app-container" :class="{ dark: isDark }">
        <!-- 主题切换按钮 -->
        <div class="theme-toggle">
          <n-button
            circle
            :type="isDark ? 'warning' : 'default'"
            @click="toggleTheme"
            size="large"
          >
            <template #icon>
              <n-icon :component="isDark ? SunnyOutline : MoonOutline" />
            </template>
          </n-button>
        </div>

        <BacktestDashboard />
      </div>
    </n-message-provider>
  </n-config-provider>
</template>

<script setup lang="ts">
import { ref } from 'vue'
import { NConfigProvider, NMessageProvider, NGlobalStyle, NButton, NIcon, darkTheme } from 'naive-ui'
import { SunnyOutline, MoonOutline } from '@vicons/ionicons5'
import BacktestDashboard from './components/BacktestDashboard.vue'

// 主题切换状态
const isDark = ref(false)

// 从localStorage读取主题偏好
const savedTheme = localStorage.getItem('theme')
if (savedTheme === 'dark') {
  isDark.value = true
}

const toggleTheme = () => {
  isDark.value = !isDark.value
  localStorage.setItem('theme', isDark.value ? 'dark' : 'light')
}
</script>

<style>
* {
  margin: 0;
  padding: 0;
  box-sizing: border-box;
}

body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial,
    sans-serif;
  margin: 0;
  padding: 0;
}

#app {
  min-height: 100vh;
}

.app-container {
  min-height: 100vh;
  position: relative;
  transition: background-color 0.3s ease;
  /* 浅色模式：简单的磨砂背景 */
  background: #f5f7fa;
}

.app-container::before {
  content: '';
  position: fixed;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  background-image:
    radial-gradient(circle at 20% 30%, rgba(99, 102, 241, 0.08) 0%, transparent 50%),
    radial-gradient(circle at 80% 70%, rgba(139, 92, 246, 0.08) 0%, transparent 50%);
  pointer-events: none;
  z-index: 0;
}

.app-container.dark {
  /* 暗色模式 */
  background: #18181b;
}

.app-container.dark::before {
  background-image:
    radial-gradient(circle at 20% 30%, rgba(99, 102, 241, 0.15) 0%, transparent 50%),
    radial-gradient(circle at 80% 70%, rgba(139, 92, 246, 0.15) 0%, transparent 50%);
}

.theme-toggle {
  position: fixed;
  top: 24px;
  right: 24px;
  z-index: 1000;
}

@media (max-width: 768px) {
  .theme-toggle {
    top: 16px;
    right: 16px;
  }
}
</style>
