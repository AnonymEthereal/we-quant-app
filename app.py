from flask import Flask, render_template, jsonify, request, send_from_directory
from flask_cors import CORS
import json
from datetime import datetime, timedelta
from portfolio_backend import BlackLittermanPortfolio
import multiprocessing
import time
import os
import pickle
import logging
import sys
import traceback

# 创建日志目录
log_dir = 'logs'
if not os.path.exists(log_dir):
    os.makedirs(log_dir)

# 生成带时间戳的日志文件名
log_filename = os.path.join(log_dir, f'backtest_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')

# 配置日志格式
log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
date_format = '%Y-%m-%d %H:%M:%S'

# 创建日志记录器
logger = logging.getLogger('backtest_app')
logger.setLevel(logging.INFO)

# 清除已有的处理器（避免重复）
logger.handlers.clear()

# 文件处理器 - 输出到文件
file_handler = logging.FileHandler(log_filename, encoding='utf-8')
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(logging.Formatter(log_format, date_format))

# 控制台处理器 - 输出到终端
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter(log_format, date_format))

# 添加处理器
logger.addHandler(file_handler)
logger.addHandler(console_handler)

logger.info(f"日志系统已启动，日志文件: {log_filename}")

# 配置Flask使用前端打包后的文件
app = Flask(__name__,
            static_folder='frontend/dist/assets',
            static_url_path='/assets',
            template_folder='frontend/dist')
CORS(app)

# 使用 Manager 来管理进程间共享的全局变量 - 延迟初始化
def init_shared_state():
    global shared_state, manager
    manager = multiprocessing.Manager()
    shared_state = manager.dict()
    shared_state['backtest_results'] = None
    shared_state['backtest_status'] = "idle"  # idle, running, completed, error
    shared_state['backtest_message'] = ""


def run_backtest_async(shared_state, start_date, end_date, initial_capital=1000000):
    """异步运行回测（在独立进程中运行，防止WindPy调用os.exit()导致Flask退出）"""
    try:
        shared_state['backtest_status'] = "running"
        shared_state['backtest_message'] = "正在初始化投资组合..."

        # 创建投资组合实例
        portfolio = BlackLittermanPortfolio(
            initial_capital=initial_capital,
            transaction_cost=0.001,
            risk_free_rate=0.03,
            max_stocks=10
        )

        shared_state['backtest_message'] = "正在运行回测，这可能需要几分钟时间..."

        # 运行回测
        results = portfolio.run_backtest(
            start_date=start_date,
            end_date=end_date,
            rebalance_freq='W',
            max_leverage=0.95
        )

        if results:
            shared_state['backtest_results'] = results
            shared_state['backtest_status'] = "completed"
            shared_state['backtest_message'] = "回测完成！"
        else:
            shared_state['backtest_status'] = "error"
            shared_state['backtest_message'] = "回测失败：未能获取有效结果"

    except Exception as e:
        shared_state['backtest_status'] = "error"
        shared_state['backtest_message'] = f"回测失败：{str(e)}"
        print(f"回测错误：{e}")
        traceback.print_exc()


@app.route('/')
def index():
    """主页 - 提供前端打包后的页面"""
    return send_from_directory('frontend/dist', 'index.html')


@app.route('/<path:path>')
def serve_static(path):
    """提供静态文件"""
    if os.path.exists(os.path.join('frontend/dist', path)):
        return send_from_directory('frontend/dist', path)
    else:
        # 如果文件不存在，返回index.html (支持前端路由)
        return send_from_directory('frontend/dist', 'index.html')


@app.route('/api/start_backtest', methods=['POST'])
def start_backtest():
    """开始回测"""
    # 初始化共享状态（如果尚未初始化）
    if 'shared_state' not in globals():
        init_shared_state()
    
    if shared_state['backtest_status'] == "running":
        return jsonify({
            'status': 'error',
            'message': '回测已在进行中'
        })

    try:
        data = request.get_json()
        start_date = data.get('start_date', '2023-01-01')
        end_date = data.get('end_date', '2024-01-01')
        initial_capital = float(data.get('initial_capital', 1000000))

        # 启动异步回测（使用进程而不是线程，防止WindPy调用os.exit()导致Flask退出）
        process = multiprocessing.Process(
            target=run_backtest_async,
            args=(shared_state, start_date, end_date, initial_capital)
        )
        process.daemon = True
        process.start()

        return jsonify({
            'status': 'success',
            'message': '回测已启动'
        })

    except Exception as e:
        shared_state['backtest_status'] = "error"
        shared_state['backtest_message'] = f"启动回测失败：{str(e)}"
        return jsonify({
            'status': 'error',
            'message': shared_state['backtest_message']
        })


@app.route('/api/backtest_status')
def get_backtest_status():
    """获取回测状态"""
    # 初始化共享状态（如果尚未初始化）
    if 'shared_state' not in globals():
        init_shared_state()
    
    return jsonify({
        'status': shared_state['backtest_status'],
        'message': shared_state['backtest_message']
    })


@app.route('/api/backtest_results')
def get_backtest_results():
    print("收到获取回测结果的请求")
    # 初始化共享状态（如果尚未初始化）
    if 'shared_state' not in globals():
        init_shared_state()
    
    backtest_results = shared_state['backtest_results']
    if backtest_results is None:
        print("没有可用的回测结果")
        return jsonify({'error': 'No backtest results available'}), 404

    # 格式化结果数据 - portfolio_backend.py 已经返回了正确格式的数据
    result_data = {
        'initial_capital': backtest_results['initial_capital'],
        'final_value': backtest_results['final_value'],
        'total_return': float(backtest_results['total_return']),
        'annual_return': float(backtest_results['annual_return']),
        'annual_volatility': float(backtest_results['annual_volatility']),
        'sharpe_ratio': float(backtest_results['sharpe_ratio']),
        'max_drawdown': float(backtest_results['max_drawdown']),
        'turnover_rate': float(backtest_results['turnover_rate']),
        'calmar_ratio': float(backtest_results['calmar_ratio']),
        'final_cash': float(backtest_results['final_cash']),
        'dates': backtest_results['dates'],
        'daily_values': backtest_results['daily_values'],
        'final_positions': backtest_results['final_positions'],
        'trades': backtest_results['trades']
    }

    print("返回回测结果，数据结构:", {
        'dates_length': len(result_data['dates']),
        'daily_values_length': len(result_data['daily_values']),
        'sample_dates': result_data['dates'][:3],
        'sample_values': result_data['daily_values'][:3]
    })
    return jsonify(result_data)


@app.route('/api/portfolio_stats')
def get_portfolio_stats():
    """获取投资组合统计信息"""
    # 初始化共享状态（如果尚未初始化）
    if 'shared_state' not in globals():
        init_shared_state()
    
    backtest_results = shared_state['backtest_results']
    if backtest_results is None:
        return jsonify({
            'status': 'error',
            'message': '没有可用的回测结果'
        })

    try:
        # 计算一些额外的统计信息
        daily_values = backtest_results['daily_values']
        dates = backtest_results['dates']
        trades = backtest_results['trades']

        # 计算月度收益
        monthly_returns = []
        if len(daily_values) > 20:  # 至少20天数据
            for i in range(20, len(daily_values), 20):  # 粗略按20天一个月
                if i < len(daily_values):
                    monthly_return = (daily_values[i] - daily_values[i - 20]) / daily_values[i - 20]
                    monthly_returns.append(monthly_return)

        # 获取最新持仓
        final_positions = backtest_results.get('final_positions', {})

        stats = {
            'total_return': backtest_results['total_return'],
            'annual_return': backtest_results['annual_return'],
            'annual_volatility': backtest_results['annual_volatility'],
            'sharpe_ratio': backtest_results['sharpe_ratio'],
            'max_drawdown': backtest_results['max_drawdown'],
            'calmar_ratio': backtest_results['calmar_ratio'],
            'turnover_rate': backtest_results['turnover_rate'],
            'final_value': backtest_results['final_value'],
            'initial_capital': backtest_results['initial_capital'],
            'final_cash': backtest_results['final_cash'],
            'total_trades': len(trades),
            'monthly_returns': monthly_returns[-12:] if len(monthly_returns) > 12 else monthly_returns,  # 最近12个月
            'current_positions': len(final_positions),
            'top_holdings': sorted(final_positions.items(), key=lambda x: x[1], reverse=True)[
                :5] if final_positions else []
        }

        return jsonify({
            'status': 'success',
            'data': stats
        })

    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f"计算统计信息失败：{str(e)}"
        })


if __name__ == '__main__':
    # multiprocessing 需要这个保护，特别是在 Windows 上
    multiprocessing.set_start_method('spawn', force=True)
    
    # 初始化共享状态
    init_shared_state()
    
    # 运行应用
    app.run(debug=True, host='0.0.0.0', port=5000)