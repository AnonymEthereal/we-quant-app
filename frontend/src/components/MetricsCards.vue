<template>
  <n-grid :cols="gridCols" :x-gap="20" :y-gap="20">
    <n-gi v-for="metric in metrics" :key="metric.label">
      <n-card :bordered="false" class="metric-card" :style="{ borderLeft: `4px solid ${metric.color}` }">
        <n-statistic :value="metric.value" :precision="metric.precision">
          <template #label>
            <n-space :size="8" align="center">
              <n-icon :component="metric.icon" :color="metric.color" :size="20" />
              <span>{{ metric.label }}</span>
            </n-space>
          </template>
          <template v-if="metric.suffix" #suffix>{{ metric.suffix }}</template>
        </n-statistic>
        <n-progress
          v-if="metric.showProgress"
          :percentage="Math.abs(metric.value)"
          :color="metric.color"
          :height="6"
          :border-radius="3"
          :show-indicator="false"
          style="margin-top: 12px"
        />
      </n-card>
    </n-gi>
  </n-grid>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { NGrid, NGi, NCard, NStatistic, NSpace, NIcon, NProgress } from 'naive-ui'
import {
  TrendingUpOutline,
  CalendarOutline,
  PulseOutline,
  SpeedometerOutline,
  TrendingDownOutline,
  SwapHorizontalOutline
} from '@vicons/ionicons5'
import type { Component } from 'vue'

interface Props {
  totalReturn: number
  annualReturn: number
  annualVolatility: number
  sharpeRatio: number
  maxDrawdown: number
  turnoverRate: number
}

const props = defineProps<Props>()

const gridCols = computed(() => {
  if (window.innerWidth >= 1400) return 3
  if (window.innerWidth >= 768) return 2
  return 1
})

interface Metric {
  label: string
  value: number
  suffix: string
  color: string
  icon: Component
  precision: number
  showProgress?: boolean
}

const metrics = computed<Metric[]>(() => [
  {
    label: '总收益率',
    value: props.totalReturn * 100,
    suffix: '%',
    color: props.totalReturn >= 0 ? '#18a058' : '#d03050',
    icon: props.totalReturn >= 0 ? TrendingUpOutline : TrendingDownOutline,
    precision: 2,
    showProgress: true
  },
  {
    label: '年化收益率',
    value: props.annualReturn * 100,
    suffix: '%',
    color: props.annualReturn >= 0 ? '#18a058' : '#d03050',
    icon: CalendarOutline,
    precision: 2,
    showProgress: true
  },
  {
    label: '年化波动率',
    value: props.annualVolatility * 100,
    suffix: '%',
    color: '#2080f0',
    icon: PulseOutline,
    precision: 2
  },
  {
    label: '夏普比率',
    value: props.sharpeRatio,
    suffix: '',
    color: props.sharpeRatio >= 1 ? '#18a058' : props.sharpeRatio >= 0 ? '#f0a020' : '#d03050',
    icon: SpeedometerOutline,
    precision: 3
  },
  {
    label: '最大回撤',
    value: Math.abs(props.maxDrawdown) * 100,
    suffix: '%',
    color: '#d03050',
    icon: TrendingDownOutline,
    precision: 2,
    showProgress: true
  },
  {
    label: '换手率',
    value: props.turnoverRate * 100,
    suffix: '%',
    color: '#7c3aed',
    icon: SwapHorizontalOutline,
    precision: 2
  }
])
</script>

<style scoped>
.metric-card {
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
  transition: all 0.3s ease;
}

.metric-card:hover {
  box-shadow: 0 4px 16px rgba(0, 0, 0, 0.12);
  transform: translateY(-2px);
}
</style>
