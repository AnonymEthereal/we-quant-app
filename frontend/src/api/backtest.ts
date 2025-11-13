import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  timeout: 600000 // 10分钟超时
})

export interface BacktestParams {
  start_date: string
  end_date: string
  initial_capital: number
}

export interface BacktestStatus {
  status: 'idle' | 'running' | 'completed' | 'error'
  message: string
}

export interface BacktestResults {
  initial_capital: number
  final_value: number
  total_return: number
  annual_return: number
  annual_volatility: number
  sharpe_ratio: number
  max_drawdown: number
  calmar_ratio: number
  turnover_rate: number
  final_cash: number
  dates: string[]
  daily_values: number[]
  final_positions: Record<string, number>
  trades: Trade[]
}

export interface Trade {
  date: string
  stock: string
  shares: number
  price: number
  value: number
  cost: number
}

export interface PortfolioStats {
  status: string
  data: {
    total_return: number
    annual_return: number
    annual_volatility: number
    sharpe_ratio: number
    max_drawdown: number
    calmar_ratio: number
    turnover_rate: number
    final_value: number
    initial_capital: number
    final_cash: number
    total_trades: number
    monthly_returns: number[]
    current_positions: number
    top_holdings: [string, number][]
  }
}

export const backtestApi = {
  // 启动回测
  startBacktest(params: BacktestParams) {
    return api.post<{ status: string; message: string }>('/start_backtest', params)
  },

  // 获取回测状态
  getBacktestStatus() {
    return api.get<BacktestStatus>('/backtest_status')
  },

  // 获取回测结果
  getBacktestResults() {
    return api.get<BacktestResults>('/backtest_results')
  },

  // 获取投资组合统计
  getPortfolioStats() {
    return api.get<PortfolioStats>('/portfolio_stats')
  }
}
