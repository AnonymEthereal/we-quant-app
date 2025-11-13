const express = require('express')
const cors = require('cors')

const app = express()
app.use(cors())
app.use(express.json())

// 模拟回测状态
let backtestStatus = 'idle'
let backtestMessage = '点击"开始回测"按钮启动算法'

// 生成模拟的日期和价值数据
function generateMockData(startDate, endDate, initialCapital) {
  const dates = []
  const dailyValues = []

  const start = new Date(startDate)
  const end = new Date(endDate)
  const days = Math.floor((end - start) / (1000 * 60 * 60 * 24))

  let currentValue = initialCapital

  for (let i = 0; i <= days; i++) {
    const date = new Date(start)
    date.setDate(date.getDate() + i)

    // 跳过周末
    if (date.getDay() !== 0 && date.getDay() !== 6) {
      dates.push(date.toISOString().split('T')[0])

      // 模拟收益波动 (-2% 到 +2%)
      const returnRate = (Math.random() - 0.48) * 0.04
      currentValue = currentValue * (1 + returnRate)
      dailyValues.push(Math.round(currentValue))
    }
  }

  return { dates, dailyValues, finalValue: dailyValues[dailyValues.length - 1] }
}

// 生成模拟交易记录
function generateMockTrades(dates, stockCodes) {
  const trades = []
  const tradeCount = Math.min(50, Math.floor(dates.length / 5))

  for (let i = 0; i < tradeCount; i++) {
    const dateIndex = Math.floor(Math.random() * dates.length)
    const stock = stockCodes[Math.floor(Math.random() * stockCodes.length)]
    const shares = Math.floor(Math.random() * 20) + 1
    const isBuy = Math.random() > 0.5
    const price = 10 + Math.random() * 90
    const value = shares * price * 100

    trades.push({
      date: dates[dateIndex],
      stock: stock,
      shares: isBuy ? shares : -shares,
      price: Number(price.toFixed(2)),
      value: Number(value.toFixed(2)),
      cost: Number((value * 0.001).toFixed(2))
    })
  }

  return trades.sort((a, b) => new Date(a.date) - new Date(b.date))
}

// POST /api/start_backtest
app.post('/api/start_backtest', (req, res) => {
  console.log('收到回测请求:', req.body)

  backtestStatus = 'running'
  backtestMessage = '正在运行回测，这可能需要几分钟时间...'

  // 模拟5秒后完成
  setTimeout(() => {
    backtestStatus = 'completed'
    backtestMessage = '回测完成！'
  }, 5000)

  res.json({
    status: 'success',
    message: '回测已启动'
  })
})

// GET /api/backtest_status
app.get('/api/backtest_status', (req, res) => {
  res.json({
    status: backtestStatus,
    message: backtestMessage
  })
})

// GET /api/backtest_results
app.get('/api/backtest_results', (req, res) => {
  if (backtestStatus !== 'completed') {
    return res.status(404).json({
      error: 'No backtest results available'
    })
  }

  const initialCapital = 1000000
  const { dates, dailyValues, finalValue } = generateMockData('2023-01-01', '2024-01-01', initialCapital)

  const stockCodes = [
    '000001.SZ', '000002.SZ', '000333.SZ', '600000.SH', '600036.SH',
    '600519.SH', '601318.SH', '601857.SH', '000858.SZ', '002415.SZ'
  ]

  const trades = generateMockTrades(dates, stockCodes)

  // 随机生成持仓
  const finalPositions = {}
  const selectedStocks = stockCodes.slice(0, Math.floor(Math.random() * 5) + 3)
  selectedStocks.forEach(stock => {
    finalPositions[stock] = Math.floor(Math.random() * 15) + 5
  })

  const totalReturn = (finalValue - initialCapital) / initialCapital
  const annualReturn = totalReturn * (252 / dates.length)
  const annualVolatility = 0.12 + Math.random() * 0.08
  const sharpeRatio = (annualReturn - 0.03) / annualVolatility
  const maxDrawdown = -(0.05 + Math.random() * 0.15)
  const calmarRatio = annualReturn / Math.abs(maxDrawdown)
  const turnoverRate = 1.2 + Math.random() * 0.8

  const finalCash = finalValue * 0.15

  res.json({
    initial_capital: initialCapital,
    final_value: finalValue,
    total_return: totalReturn,
    annual_return: annualReturn,
    annual_volatility: annualVolatility,
    sharpe_ratio: sharpeRatio,
    max_drawdown: maxDrawdown,
    calmar_ratio: calmarRatio,
    turnover_rate: turnoverRate,
    final_cash: finalCash,
    dates: dates,
    daily_values: dailyValues,
    final_positions: finalPositions,
    trades: trades
  })
})

// GET /api/portfolio_stats
app.get('/api/portfolio_stats', (req, res) => {
  if (backtestStatus !== 'completed') {
    return res.json({
      status: 'error',
      message: '没有可用的回测结果'
    })
  }

  const initialCapital = 1000000
  const { finalValue } = generateMockData('2023-01-01', '2024-01-01', initialCapital)

  const totalReturn = (finalValue - initialCapital) / initialCapital
  const annualReturn = totalReturn * 1.5

  res.json({
    status: 'success',
    data: {
      total_return: totalReturn,
      annual_return: annualReturn,
      annual_volatility: 0.15,
      sharpe_ratio: 1.2,
      max_drawdown: -0.08,
      calmar_ratio: 2.5,
      turnover_rate: 1.8,
      final_value: finalValue,
      initial_capital: initialCapital,
      final_cash: finalValue * 0.15,
      total_trades: 45,
      monthly_returns: [0.05, -0.02, 0.08, 0.03, -0.01, 0.06, 0.04, 0.02, -0.03, 0.07, 0.01, 0.05],
      current_positions: 8,
      top_holdings: [
        ['600519.SH', 15],
        ['000001.SZ', 12],
        ['601318.SH', 10],
        ['600036.SH', 8],
        ['000858.SZ', 7]
      ]
    }
  })
})

const PORT = 5000
app.listen(PORT, () => {
  console.log(`🚀 Mock服务器运行在 http://localhost:${PORT}`)
  console.log(`📊 可用的API端点:`)
  console.log(`   POST http://localhost:${PORT}/api/start_backtest`)
  console.log(`   GET  http://localhost:${PORT}/api/backtest_status`)
  console.log(`   GET  http://localhost:${PORT}/api/backtest_results`)
  console.log(`   GET  http://localhost:${PORT}/api/portfolio_stats`)
})
