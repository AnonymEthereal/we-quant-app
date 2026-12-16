"""
准备英伟达股票数据
下载英伟达及相关股票的历史数据
"""
import yfinance as yf
import pandas as pd
import os
from datetime import datetime, timedelta


def download_stock_data(symbol, period="5y", name=None):
    """
    下载单个股票数据

    参数:
        symbol: 股票代码（如 'NVDA'）
        period: 数据周期（如 '5y', '2y', '1y'）
        name: 股票名称（用于显示）
    """
    if name is None:
        name = symbol

    print(f"正在下载 {name} ({symbol})...")

    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period)

        if df.empty:
            print(f"  ✗ {symbol} 下载失败：无数据返回")
            return None

        # 重命名列以符合 Qlib 格式
        df = df.rename(columns={
            'Open': 'open',
            'High': 'high',
            'Low': 'low',
            'Close': 'close',
            'Volume': 'volume'
        })

        # 选择需要的列
        df = df[['open', 'high', 'low', 'close', 'volume']]

        print(f"  ✓ {symbol} 下载完成")
        print(f"    - 数据范围: {df.index[0].date()} 至 {df.index[-1].date()}")
        print(f"    - 数据条数: {len(df)}")

        return df

    except Exception as e:
        print(f"  ✗ {symbol} 下载失败: {e}")
        return None


def download_all_stocks():
    """下载所有相关股票数据"""

    # 定义股票列表
    stocks = {
        'NVDA': '英伟达 (NVIDIA)',
        'AMD': 'AMD (竞争对手)',
        'INTC': '英特尔 (竞争对手)',
        'TSM': '台积电 (供应链)',
        'MSFT': '微软 (大客户)',
        'GOOGL': '谷歌 (大客户)',
        'AMZN': '亚马逊 (大客户)',
        'META': 'Meta (大客户)',
        'AAPL': '苹果 (大客户)',
        'QQQ': '纳斯达克100 (市场基准)',
        'SPY': '标普500 (市场基准)',
    }

    # 创建输出目录
    output_dir = './nvidia_data'
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("开始下载股票数据")
    print("=" * 60)

    # 下载数据
    results = {}
    for symbol, name in stocks.items():
        df = download_stock_data(symbol, period="5y", name=name)
        if df is not None:
            # 保存到 CSV
            filepath = f'{output_dir}/{symbol}.csv'
            df.to_csv(filepath)
            results[symbol] = df
            print(f"    - 已保存到: {filepath}\n")
        else:
            print(f"    - 跳过 {symbol}\n")

    print("=" * 60)
    print(f"下载完成！成功下载 {len(results)}/{len(stocks)} 个股票")
    print(f"数据已保存到: {output_dir}/")
    print("=" * 60)

    # 生成数据摘要
    if results:
        print("\n数据摘要:")
        summary = pd.DataFrame({
            symbol: {
                '开始日期': df.index[0].date(),
                '结束日期': df.index[-1].date(),
                '数据条数': len(df),
                '最新收盘价': f"${df['close'].iloc[-1]:.2f}"
            }
            for symbol, df in results.items()
        }).T
        print(summary)

    return results


def analyze_nvidia_data():
    """分析英伟达数据"""

    filepath = './nvidia_data/NVDA.csv'

    if not os.path.exists(filepath):
        print(f"错误: 找不到文件 {filepath}")
        print("请先运行 download_all_stocks() 下载数据")
        return

    print("\n" + "=" * 60)
    print("英伟达股票数据分析")
    print("=" * 60)

    df = pd.read_csv(filepath, index_col=0, parse_dates=True)

    # 基本统计
    print("\n1. 基本统计信息:")
    print(df.describe())

    # 收益率分析
    df['return_1d'] = df['close'].pct_change()
    df['return_1w'] = df['close'].pct_change(5)
    df['return_1m'] = df['close'].pct_change(20)

    print("\n2. 收益率统计:")
    print(f"日收益率均值: {df['return_1d'].mean()*100:.4f}%")
    print(f"日收益率标准差: {df['return_1d'].std()*100:.4f}%")
    print(f"周收益率均值: {df['return_1w'].mean()*100:.4f}%")
    print(f"月收益率均值: {df['return_1m'].mean()*100:.4f}%")

    # 价格变化
    start_price = df['close'].iloc[0]
    end_price = df['close'].iloc[-1]
    total_return = (end_price - start_price) / start_price

    print("\n3. 总体表现:")
    print(f"起始价格: ${start_price:.2f}")
    print(f"最新价格: ${end_price:.2f}")
    print(f"总收益率: {total_return*100:.2f}%")
    print(f"最高价格: ${df['close'].max():.2f} ({df['close'].idxmax().date()})")
    print(f"最低价格: ${df['close'].min():.2f} ({df['close'].idxmin().date()})")

    # 波动性分析
    print("\n4. 波动性分析:")
    print(f"年化波动率: {df['return_1d'].std() * (252**0.5) * 100:.2f}%")
    print(f"最大单日涨幅: {df['return_1d'].max()*100:.2f}%")
    print(f"最大单日跌幅: {df['return_1d'].min()*100:.2f}%")

    # 成交量分析
    print("\n5. 成交量分析:")
    print(f"平均日成交量: {df['volume'].mean()/1e6:.2f}M")
    print(f"最大日成交量: {df['volume'].max()/1e6:.2f}M ({df['volume'].idxmax().date()})")

    return df


def create_quick_visualization():
    """创建快速可视化"""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates

        filepath = './nvidia_data/NVDA.csv'
        if not os.path.exists(filepath):
            print("错误: 找不到 NVDA 数据文件")
            return

        df = pd.read_csv(filepath, index_col=0, parse_dates=True)

        # 创建图表
        fig, axes = plt.subplots(2, 1, figsize=(15, 10))

        # 价格图
        axes[0].plot(df.index, df['close'], linewidth=2, color='#76B900')
        axes[0].set_title('NVIDIA (NVDA) 股价走势', fontsize=16, fontweight='bold')
        axes[0].set_ylabel('价格 ($)', fontsize=12)
        axes[0].grid(True, alpha=0.3)
        axes[0].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))

        # 成交量图
        axes[1].bar(df.index, df['volume']/1e6, color='#76B900', alpha=0.6)
        axes[1].set_title('成交量', fontsize=16, fontweight='bold')
        axes[1].set_xlabel('日期', fontsize=12)
        axes[1].set_ylabel('成交量 (百万股)', fontsize=12)
        axes[1].grid(True, alpha=0.3)
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))

        plt.tight_layout()

        # 保存图表
        os.makedirs('./analysis', exist_ok=True)
        plt.savefig('./analysis/nvda_overview.png', dpi=150, bbox_inches='tight')
        print("\n图表已保存到: ./analysis/nvda_overview.png")

        # 显示图表
        plt.show()

    except ImportError:
        print("\n提示: 安装 matplotlib 以生成可视化图表")
        print("运行: pip install matplotlib")


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("英伟达股价预测 - 数据准备工具")
    print("=" * 60)

    # 下载数据
    results = download_all_stocks()

    if 'NVDA' in results:
        # 分析数据
        analyze_nvidia_data()

        # 创建可视化（如果 matplotlib 可用）
        try:
            create_quick_visualization()
        except:
            pass

    print("\n✓ 数据准备完成！")
    print("\n下一步:")
    print("1. 运行因子挖掘: rdagent fin_factor")
    print("2. 或查看自定义因子示例: python custom_factors.py")


if __name__ == "__main__":
    main()
