<template>
  <div class="dashboard">
    <n-space vertical :size="24">
      <!-- 标题 -->
      <div class="header">
        <n-h1 prefix="bar" style="margin: 0">
          <n-text type="primary">Black-Litterman 投资组合算法</n-text>
        </n-h1>
        <n-text depth="3">基于Wind数据的智能投资组合优化系统</n-text>
      </div>

      <!-- 控制面板 -->
      <ControlPanel
        :loading="loading"
        :status="status"
        :status-message="statusMessage"
        @start-backtest="handleStartBacktest"
      />

      <!-- 加载中提示 -->
      <n-card v-if="loading" :bordered="false">
        <n-space vertical align="center" :size="16">
          <n-spin size="large" />
          <n-text>正在运行回测，请稍候...</n-text>
          <n-text depth="3" style="font-size: 14px">
            这可能需要几分钟时间，取决于数据量大小
          </n-text>
        </n-space>
      </n-card>

      <!-- 结果展示 -->
      <template v-if="results">
        <!-- 绩效指标 -->
        <MetricsCards
          :total-return="results.total_return"
          :annual-return="results.annual_return"
          :annual-volatility="results.annual_volatility"
          :sharpe-ratio="results.sharpe_ratio"
          :max-drawdown="results.max_drawdown"
          :turnover-rate="results.turnover_rate"
        />

        <!-- 价值曲线图表 -->
        <PortfolioChart
          :dates="results.dates"
          :values="results.daily_values"
          :initial-capital="results.initial_capital"
        />

        <!-- 持仓和交易记录 -->
        <n-grid :cols="2" :x-gap="20" responsive="screen">
          <n-gi :span="isMobile ? 2 : 1">
            <HoldingsTable :holdings="results.final_positions" :final-value="results.final_value" />
          </n-gi>
          <n-gi :span="isMobile ? 2 : 1">
            <n-card title="资金情况" :bordered="false" style="box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06)">
              <n-space vertical :size="16">
                <n-statistic label="初始资金" :value="results.initial_capital">
                  <template #prefix>¥</template>
                </n-statistic>
                <n-statistic label="最终价值" :value="results.final_value">
                  <template #prefix>¥</template>
                </n-statistic>
                <n-statistic label="剩余现金" :value="results.final_cash">
                  <template #prefix>¥</template>
                </n-statistic>
                <n-divider />
                <n-statistic label="总收益" :value="results.final_value - results.initial_capital">
                  <template #prefix>¥</template>
                </n-statistic>
              </n-space>
            </n-card>
          </n-gi>
        </n-grid>

        <!-- 交易记录 -->
        <TradesTable :trades="results.trades" />
      </template>
    </n-space>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import {
  NH1,
  NText,
  NSpace,
  NCard,
  NSpin,
  NGrid,
  NGi,
  NStatistic,
  NDivider,
  useMessage
} from 'naive-ui'
import ControlPanel from './ControlPanel.vue'
import MetricsCards from './MetricsCards.vue'
import PortfolioChart from './PortfolioChart.vue'
import HoldingsTable from './HoldingsTable.vue'
import TradesTable from './TradesTable.vue'
import { backtestApi, type BacktestResults, type BacktestParams } from '@/api/backtest'

const message = useMessage()

const loading = ref(false)
const status = ref<'idle' | 'running' | 'completed' | 'error'>('idle')
const statusMessage = ref('点击"开始回测"按钮启动算法')
const results = ref<BacktestResults | null>(null)

const isMobile = computed(() => window.innerWidth < 768)

let statusCheckInterval: number | null = null

const handleStartBacktest = async (params: BacktestParams) => {
  try {
    loading.value = true
    status.value = 'running'
    statusMessage.value = '正在启动回测...'

    const { data } = await backtestApi.startBacktest(params)

    if (data.status === 'success') {
      message.success('回测已启动')
      statusMessage.value = '回测已启动，正在获取数据...'
      startStatusCheck()
    } else {
      message.error(`启动回测失败：${data.message}`)
      status.value = 'error'
      statusMessage.value = data.message
      loading.value = false
    }
  } catch (error: any) {
    message.error(`启动回测失败：${error.message}`)
    status.value = 'error'
    statusMessage.value = `网络错误：${error.message}`
    loading.value = false
  }
}

const startStatusCheck = () => {
  statusCheckInterval = window.setInterval(async () => {
    try {
      const { data } = await backtestApi.getBacktestStatus()

      status.value = data.status
      statusMessage.value = data.message

      if (data.status === 'completed') {
        stopStatusCheck()
        await loadResults()
        loading.value = false
        message.success('回测完成！')
      } else if (data.status === 'error') {
        stopStatusCheck()
        loading.value = false
        message.error('回测失败')
      }
    } catch (error) {
      console.error('检查回测状态失败：', error)
    }
  }, 3000)
}

const stopStatusCheck = () => {
  if (statusCheckInterval) {
    clearInterval(statusCheckInterval)
    statusCheckInterval = null
  }
}

const loadResults = async () => {
  try {
    const { data } = await backtestApi.getBacktestResults()
    results.value = data
  } catch (error: any) {
    message.error(`加载结果失败：${error.message}`)
  }
}

// 页面加载时检查是否有现有结果
onMounted(async () => {
  try {
    const { data: statusData } = await backtestApi.getBacktestStatus()
    status.value = statusData.status
    statusMessage.value = statusData.message

    if (statusData.status === 'completed') {
      await loadResults()
    } else if (statusData.status === 'running') {
      loading.value = true
      startStatusCheck()
    }
  } catch (error) {
    console.error('检查初始状态失败：', error)
  }
})
</script>

<style scoped>
.dashboard {
  max-width: 1400px;
  margin: 0 auto;
  padding: 24px;
}

.header {
  text-align: center;
  padding: 40px 0 20px;
}

@media (max-width: 768px) {
  .dashboard {
    padding: 16px;
  }

  .header {
    padding: 20px 0 10px;
  }
}
</style>
