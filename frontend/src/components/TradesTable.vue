<template>
  <n-card title="交易记录" :bordered="false" class="trades-card">
    <template #header-extra>
      <n-text depth="3" style="font-size: 14px">
        {{ trades.length > 0 ? `显示最近 ${Math.min(displayCount, trades.length)} 条记录，共 ${trades.length} 条` : '' }}
      </n-text>
    </template>

    <n-empty v-if="!trades || trades.length === 0" description="暂无交易记录" />
    <n-data-table
      v-else
      :columns="columns"
      :data="tableData"
      :pagination="pagination"
      :bordered="false"
      :single-line="false"
      size="medium"
      striped
    />
  </n-card>
</template>

<script setup lang="ts">
import { computed, h } from 'vue'
import { NCard, NDataTable, NEmpty, NTag, NText } from 'naive-ui'
import type { DataTableColumns } from 'naive-ui'
import type { Trade } from '@/api/backtest'

interface Props {
  trades: Trade[]
  displayCount?: number
}

const props = withDefaults(defineProps<Props>(), {
  displayCount: 50
})

interface TradeRow extends Trade {
  key: string
  type: 'buy' | 'sell'
}

const tableData = computed<TradeRow[]>(() => {
  if (!props.trades) return []

  return props.trades
    .slice(-props.displayCount)
    .reverse()
    .map((trade, index) => ({
      ...trade,
      key: `${trade.date}-${trade.stock}-${index}`,
      type: trade.shares > 0 ? 'buy' : 'sell'
    }))
})

const pagination = computed(() => ({
  pageSize: 20,
  showSizePicker: true,
  pageSizes: [10, 20, 50],
  showQuickJumper: true
}))

const columns = computed<DataTableColumns<TradeRow>>(() => [
  {
    title: '日期',
    key: 'date',
    width: 120,
    sorter: (a, b) => new Date(a.date).getTime() - new Date(b.date).getTime(),
    defaultSortOrder: 'descend'
  },
  {
    title: '类型',
    key: 'type',
    width: 80,
    render: (row) => {
      return h(
        NTag,
        {
          type: row.type === 'buy' ? 'success' : 'error',
          size: 'small'
        },
        { default: () => (row.type === 'buy' ? '买入' : '卖出') }
      )
    },
    filter: true,
    filterOptions: [
      { label: '买入', value: 'buy' },
      { label: '卖出', value: 'sell' }
    ],
    filterMultiple: false
  },
  {
    title: '股票代码',
    key: 'stock',
    width: 120
  },
  {
    title: '手数',
    key: 'shares',
    width: 100,
    align: 'right',
    render: (row) => Math.abs(row.shares).toLocaleString()
  },
  {
    title: '价格',
    key: 'price',
    width: 100,
    align: 'right',
    render: (row) => `¥${row.price.toFixed(2)}`
  },
  {
    title: '金额',
    key: 'value',
    width: 120,
    align: 'right',
    render: (row) => `¥${row.value.toLocaleString()}`
  },
  {
    title: '手续费',
    key: 'cost',
    width: 100,
    align: 'right',
    render: (row) => `¥${row.cost.toFixed(2)}`
  }
])
</script>

<style scoped>
.trades-card {
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
}
</style>
