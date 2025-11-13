<template>
  <n-card title="回测参数设置" size="large" :bordered="false" class="control-panel">
    <n-space vertical :size="20">
      <n-form ref="formRef" :model="formData" :rules="rules" label-placement="left" label-width="100">
        <n-grid :cols="2" :x-gap="20">
          <n-gi>
            <n-form-item label="开始日期" path="startDate">
              <n-date-picker
                v-model:value="formData.startDate"
                type="date"
                clearable
                style="width: 100%"
                :is-date-disabled="(ts: number) => ts > Date.now()"
              />
            </n-form-item>
          </n-gi>
          <n-gi>
            <n-form-item label="结束日期" path="endDate">
              <n-date-picker
                v-model:value="formData.endDate"
                type="date"
                clearable
                style="width: 100%"
                :is-date-disabled="(ts: number) => ts > Date.now() || ts < (formData.startDate || 0)"
              />
            </n-form-item>
          </n-gi>
        </n-grid>

        <n-form-item label="初始资金" path="initialCapital">
          <n-input-number
            v-model:value="formData.initialCapital"
            :min="100000"
            :step="100000"
            :format="(value: number | null) => value ? `¥ ${value.toLocaleString()}` : ''"
            :parse="(input: string) => Number(input.replace(/[^\d]/g, ''))"
            style="width: 100%"
          >
            <template #suffix>元</template>
          </n-input-number>
        </n-form-item>
      </n-form>

      <n-button
        type="primary"
        size="large"
        block
        :loading="loading"
        :disabled="loading"
        @click="handleStartBacktest"
      >
        <template #icon>
          <n-icon><RocketOutline /></n-icon>
        </template>
        {{ loading ? '回测运行中...' : '开始回测' }}
      </n-button>

      <n-alert v-if="statusMessage" :type="statusType" :title="statusTitle">
        {{ statusMessage }}
      </n-alert>
    </n-space>
  </n-card>
</template>

<script setup lang="ts">
import { ref, computed } from 'vue'
import { NCard, NSpace, NForm, NFormItem, NGrid, NGi, NDatePicker, NInputNumber, NButton, NIcon, NAlert, useMessage, type FormInst, type FormRules } from 'naive-ui'
import { RocketOutline } from '@vicons/ionicons5'
import dayjs from 'dayjs'

interface FormData {
  startDate: number | null
  endDate: number | null
  initialCapital: number
}

const emit = defineEmits<{
  startBacktest: [params: { start_date: string; end_date: string; initial_capital: number }]
}>()

const message = useMessage()
const formRef = ref<FormInst | null>(null)

// 默认值：最近一年
const oneYearAgo = dayjs().subtract(1, 'year').valueOf()
const today = dayjs().valueOf()

const formData = ref<FormData>({
  startDate: oneYearAgo,
  endDate: today,
  initialCapital: 1000000
})

const rules: FormRules = {
  startDate: [
    { type: 'number', required: true, message: '请选择开始日期', trigger: 'blur' }
  ],
  endDate: [
    { type: 'number', required: true, message: '请选择结束日期', trigger: 'blur' }
  ],
  initialCapital: [
    { type: 'number', required: true, message: '请输入初始资金', trigger: 'blur' },
    { type: 'number', min: 100000, message: '初始资金不能少于10万元', trigger: 'blur' }
  ]
}

const statusType = computed(() => {
  const typeMap = {
    idle: 'default',
    running: 'info',
    completed: 'success',
    error: 'error'
  }
  return typeMap[props.status] as 'default' | 'info' | 'success' | 'error'
})

const statusTitle = computed(() => {
  const titleMap = {
    idle: '就绪',
    running: '运行中',
    completed: '已完成',
    error: '错误'
  }
  return titleMap[props.status]
})

const props = defineProps<{
  loading: boolean
  status: 'idle' | 'running' | 'completed' | 'error'
  statusMessage: string
}>()

const handleStartBacktest = async () => {
  if (!formRef.value) return

  try {
    await formRef.value.validate()

    if (!formData.value.startDate || !formData.value.endDate) {
      message.error('请选择开始和结束日期')
      return
    }

    if (formData.value.startDate >= formData.value.endDate) {
      message.error('开始日期必须早于结束日期')
      return
    }

    emit('startBacktest', {
      start_date: dayjs(formData.value.startDate).format('YYYY-MM-DD'),
      end_date: dayjs(formData.value.endDate).format('YYYY-MM-DD'),
      initial_capital: formData.value.initialCapital
    })
  } catch (error) {
    console.error('表单验证失败:', error)
  }
}
</script>

<style scoped>
.control-panel {
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.08);
}
</style>
