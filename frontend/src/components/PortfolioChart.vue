<template>
  <n-card title="投资组合价值曲线" :bordered="false" class="chart-card">
    <v-chart :option="chartOption" :autoresize="true" style="height: 400px" />
  </n-card>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { NCard } from 'naive-ui'
import { use } from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'
import { LineChart } from 'echarts/charts'
import {
  TitleComponent,
  TooltipComponent,
  GridComponent,
  LegendComponent,
  DataZoomComponent
} from 'echarts/components'
import VChart from 'vue-echarts'
import type { ComposeOption } from 'echarts/core'
import type { LineSeriesOption } from 'echarts/charts'
import type {
  TitleComponentOption,
  TooltipComponentOption,
  GridComponentOption,
  LegendComponentOption,
  DataZoomComponentOption
} from 'echarts/components'

use([
  CanvasRenderer,
  LineChart,
  TitleComponent,
  TooltipComponent,
  GridComponent,
  LegendComponent,
  DataZoomComponent
])

type ECOption = ComposeOption<
  | LineSeriesOption
  | TitleComponentOption
  | TooltipComponentOption
  | GridComponentOption
  | LegendComponentOption
  | DataZoomComponentOption
>

interface Props {
  dates: string[]
  values: number[]
  initialCapital: number
}

const props = defineProps<Props>()

const chartOption = computed<ECOption>(() => ({
  tooltip: {
    trigger: 'axis',
    formatter: (params: any) => {
      const date = params[0].axisValue
      const value = params[0].data
      const returnRate = ((value - props.initialCapital) / props.initialCapital * 100).toFixed(2)
      return `
        <div style="padding: 4px 8px;">
          <div style="margin-bottom: 4px; font-weight: bold;">${date}</div>
          <div>组合价值: ¥${value.toLocaleString()}</div>
          <div>收益率: ${returnRate}%</div>
        </div>
      `
    },
    backgroundColor: 'rgba(255, 255, 255, 0.95)',
    borderColor: '#e0e0e6',
    borderWidth: 1,
    textStyle: {
      color: '#333'
    }
  },
  grid: {
    left: '3%',
    right: '4%',
    bottom: '15%',
    top: '10%',
    containLabel: true
  },
  xAxis: {
    type: 'category',
    data: props.dates,
    boundaryGap: false,
    axisLine: {
      lineStyle: {
        color: '#e0e0e6'
      }
    },
    axisLabel: {
      color: '#666',
      rotate: 45
    }
  },
  yAxis: {
    type: 'value',
    axisLine: {
      lineStyle: {
        color: '#e0e0e6'
      }
    },
    axisLabel: {
      color: '#666',
      formatter: (value: number) => `¥${(value / 10000).toFixed(1)}万`
    },
    splitLine: {
      lineStyle: {
        color: '#f0f0f5',
        type: 'dashed'
      }
    }
  },
  dataZoom: [
    {
      type: 'inside',
      start: 0,
      end: 100
    },
    {
      type: 'slider',
      start: 0,
      end: 100,
      height: 20,
      bottom: '5%',
      borderColor: '#e0e0e6',
      fillerColor: 'rgba(32, 128, 240, 0.15)',
      handleStyle: {
        color: '#2080f0'
      },
      textStyle: {
        color: '#666'
      }
    }
  ],
  series: [
    {
      name: '投资组合价值',
      type: 'line',
      data: props.values,
      smooth: true,
      symbol: 'none',
      lineStyle: {
        width: 2,
        color: '#2080f0'
      },
      areaStyle: {
        color: {
          type: 'linear',
          x: 0,
          y: 0,
          x2: 0,
          y2: 1,
          colorStops: [
            { offset: 0, color: 'rgba(32, 128, 240, 0.3)' },
            { offset: 1, color: 'rgba(32, 128, 240, 0.05)' }
          ]
        }
      },
      markLine: {
        silent: true,
        symbol: 'none',
        lineStyle: {
          color: '#f0a020',
          type: 'dashed'
        },
        data: [
          {
            yAxis: props.initialCapital,
            label: {
              formatter: '初始资金',
              position: 'end'
            }
          }
        ]
      }
    }
  ]
}))
</script>

<style scoped>
.chart-card {
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
}
</style>
