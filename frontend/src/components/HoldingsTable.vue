<template>
  <n-card title="最新持仓" :bordered="false" class="holdings-card">
    <n-empty v-if="!holdings || Object.keys(holdings).length === 0" description="暂无持仓数据" />
    <n-data-table
      v-else
      :columns="columns"
      :data="tableData"
      :pagination="false"
      :bordered="false"
      :single-line="false"
      size="medium"
      striped
    />
  </n-card>
</template>

<script setup lang="ts">
import { computed, h } from 'vue'
import { NCard, NDataTable, NEmpty, NTag } from 'naive-ui'
import type { DataTableColumns } from 'naive-ui'

interface Props {
  holdings: Record<string, number>
  finalValue: number
}

const props = defineProps<Props>()

interface HoldingRow {
  key: string
  stock: string
  shares: number
  lots: number
}

const tableData = computed<HoldingRow[]>(() => {
  if (!props.holdings) return []

  return Object.entries(props.holdings)
    .map(([stock, lots]) => ({
      key: stock,
      stock,
      shares: lots * 100,
      lots
    }))
    .sort((a, b) => b.lots - a.lots)
})

const columns = computed<DataTableColumns<HoldingRow>>(() => [
  {
    title: '股票代码',
    key: 'stock',
    width: 150,
    render: (row) => {
      const isShanghai = row.stock.includes('.SH')
      return h(
        NTag,
        {
          type: isShanghai ? 'success' : 'info',
          size: 'small'
        },
        { default: () => row.stock }
      )
    }
  },
  {
    title: '持仓手数',
    key: 'lots',
    width: 120,
    align: 'right',
    render: (row) => row.lots.toLocaleString()
  },
  {
    title: '持仓股数',
    key: 'shares',
    width: 120,
    align: 'right',
    render: (row) => row.shares.toLocaleString()
  }
])
</script>

<style scoped>
.holdings-card {
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
}
</style>
