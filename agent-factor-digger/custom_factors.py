"""
自定义英伟达预测因子库

这个文件包含了专门为英伟达股价预测设计的量化因子
"""
import pandas as pd
import numpy as np
from typing import Union


class NvidiaFactors:
    """英伟达专属因子库"""

    @staticmethod
    def gpu_momentum(close: pd.Series, volume: pd.Series, period: int = 20) -> pd.Series:
        """
        GPU 市场动量因子

        核心思想:
        - 结合价格趋势和成交量变化
        - 价格上涨 + 成交量放大 = 强劲动量

        参数:
            close: 收盘价序列
            volume: 成交量序列
            period: 计算周期（默认20天）

        返回:
            momentum: 动量值，正值表示上涨动量，负值表示下跌动量
        """
        # 价格动量（相对于均线的偏离）
        price_momentum = close / close.rolling(period).mean() - 1

        # 成交量动量（相对于平均成交量的偏离）
        volume_momentum = volume / volume.rolling(period).mean() - 1

        # 组合动量（价格动量 × 成交量权重）
        momentum = price_momentum * (1 + volume_momentum)

        return momentum

    @staticmethod
    def volatility_adjusted_return(close: pd.Series, period: int = 20) -> pd.Series:
        """
        波动率调整收益因子

        核心思想:
        - 类似夏普比率，寻找高收益低风险的机会
        - 收益率 / 波动率 = 风险调整后收益

        参数:
            close: 收盘价序列
            period: 计算周期

        返回:
            adjusted_return: 调整后收益
        """
        # 计算周期收益率
        returns = close.pct_change(period)

        # 计算波动率（标准差）
        volatility = close.pct_change().rolling(period).std()

        # 风险调整后收益（添加小常数避免除零）
        adjusted_return = returns / (volatility + 1e-6)

        return adjusted_return

    @staticmethod
    def price_volume_divergence(close: pd.Series, volume: pd.Series, period: int = 10) -> pd.Series:
        """
        量价背离因子

        核心思想:
        - 价格上涨但成交量下降 → 可能见顶（负背离）
        - 价格下跌但成交量放大 → 可能见底（正背离）

        参数:
            close: 收盘价序列
            volume: 成交量序列
            period: 计算周期

        返回:
            divergence: 背离度，1=同向，-1=背离
        """
        # 价格变化方向
        price_change = close.pct_change(period)

        # 成交量变化方向
        volume_change = volume.pct_change(period)

        # 背离度（同号为1，异号为-1）
        divergence = np.sign(price_change) * np.sign(volume_change)

        return divergence

    @staticmethod
    def trend_strength(close: pd.Series, high: pd.Series, low: pd.Series, period: int = 14) -> pd.Series:
        """
        趋势强度因子 (基于 ADX)

        核心思想:
        - 衡量趋势的强度（不论方向）
        - 高 ADX = 强趋势，低 ADX = 震荡

        参数:
            close: 收盘价序列
            high: 最高价序列
            low: 最低价序列
            period: 计算周期

        返回:
            strength: 趋势强度 (0-100)
        """
        # 计算真实波动范围 (True Range)
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # 平滑 TR 得到 ATR
        atr = tr.rolling(period).mean()

        # 方向性移动
        plus_dm = high - high.shift(1)
        minus_dm = low.shift(1) - low

        # 只保留正值
        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm < 0] = 0

        # 方向性指标
        plus_di = 100 * (plus_dm.rolling(period).mean() / (atr + 1e-6))
        minus_di = 100 * (minus_dm.rolling(period).mean() / (atr + 1e-6))

        # 计算 DX 和 ADX
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-6)
        adx = dx.rolling(period).mean()

        return adx

    @staticmethod
    def mean_reversion(close: pd.Series, period: int = 20, std_multiplier: float = 2) -> pd.Series:
        """
        均值回归因子（布林带）

        核心思想:
        - 价格偏离均线过多时倾向于回归
        - 标准化偏离度表示回归潜力

        参数:
            close: 收盘价序列
            period: 计算周期
            std_multiplier: 标准差倍数

        返回:
            reversion: 回归信号，>2 超买，<-2 超卖
        """
        # 移动平均
        ma = close.rolling(period).mean()

        # 标准差
        std = close.rolling(period).std()

        # 标准化偏离度（布林带百分比）
        reversion = (close - ma) / (std + 1e-6)

        return reversion

    @staticmethod
    def rsi_factor(close: pd.Series, period: int = 14) -> pd.Series:
        """
        相对强弱指标 (RSI)

        核心思想:
        - 衡量价格上涨和下跌的相对力量
        - RSI > 70 超买，RSI < 30 超卖

        参数:
            close: 收盘价序列
            period: 计算周期

        返回:
            rsi: RSI 值 (0-100)
        """
        # 计算价格变化
        delta = close.diff()

        # 分离涨跌
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)

        # 平均涨跌幅
        avg_gain = gain.rolling(period).mean()
        avg_loss = loss.rolling(period).mean()

        # RS 和 RSI
        rs = avg_gain / (avg_loss + 1e-6)
        rsi = 100 - (100 / (1 + rs))

        return rsi

    @staticmethod
    def macd_signal(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
        """
        MACD 信号因子

        核心思想:
        - 快速均线和慢速均线的差异
        - MACD > Signal 看涨，MACD < Signal 看跌

        参数:
            close: 收盘价序列
            fast: 快线周期
            slow: 慢线周期
            signal: 信号线周期

        返回:
            macd_diff: MACD 柱状图值
        """
        # 计算 EMA
        ema_fast = close.ewm(span=fast).mean()
        ema_slow = close.ewm(span=slow).mean()

        # MACD 线
        macd = ema_fast - ema_slow

        # 信号线
        signal_line = macd.ewm(span=signal).mean()

        # MACD 柱状图
        macd_diff = macd - signal_line

        return macd_diff

    @staticmethod
    def correlation_with_market(close: pd.Series, market_close: pd.Series, period: int = 20) -> pd.Series:
        """
        与市场的相关性因子

        核心思想:
        - 衡量个股与市场的联动性
        - 低相关性可能表示独立走势

        参数:
            close: 个股收盘价
            market_close: 市场指数收盘价
            period: 计算周期

        返回:
            correlation: 滚动相关系数
        """
        # 计算收益率
        stock_returns = close.pct_change()
        market_returns = market_close.pct_change()

        # 滚动相关系数
        correlation = stock_returns.rolling(period).corr(market_returns)

        return correlation


def test_factors():
    """测试所有因子"""
    print("=" * 60)
    print("测试英伟达因子库")
    print("=" * 60)

    # 检查是否有数据
    import os
    if not os.path.exists('./nvidia_data/NVDA.csv'):
        print("\n错误: 找不到英伟达数据文件")
        print("请先运行: python prepare_nvidia_data.py")
        return

    # 加载数据
    print("\n1. 加载数据...")
    df = pd.read_csv('./nvidia_data/NVDA.csv', index_col=0, parse_dates=True)
    print(f"   ✓ 加载完成：{len(df)} 条数据")

    # 初始化因子计算器
    factors = NvidiaFactors()

    # 计算所有因子
    print("\n2. 计算因子...")
    factor_list = []

    print("   - 计算 GPU 动量因子...")
    df['gpu_momentum'] = factors.gpu_momentum(df['close'], df['volume'])
    factor_list.append('gpu_momentum')

    print("   - 计算波动率调整收益因子...")
    df['vol_adj_return'] = factors.volatility_adjusted_return(df['close'])
    factor_list.append('vol_adj_return')

    print("   - 计算量价背离因子...")
    df['pv_divergence'] = factors.price_volume_divergence(df['close'], df['volume'])
    factor_list.append('pv_divergence')

    print("   - 计算趋势强度因子...")
    df['trend_strength'] = factors.trend_strength(df['close'], df['high'], df['low'])
    factor_list.append('trend_strength')

    print("   - 计算均值回归因子...")
    df['mean_reversion'] = factors.mean_reversion(df['close'])
    factor_list.append('mean_reversion')

    print("   - 计算 RSI 因子...")
    df['rsi'] = factors.rsi_factor(df['close'])
    factor_list.append('rsi')

    print("   - 计算 MACD 因子...")
    df['macd'] = factors.macd_signal(df['close'])
    factor_list.append('macd')

    print(f"   ✓ 完成：计算了 {len(factor_list)} 个因子")

    # 显示最近的因子值
    print("\n3. 最近的因子值:")
    print(df[['close'] + factor_list].tail(10))

    # 计算因子与未来收益的相关性
    print("\n4. 因子有效性分析（相关性）:")
    print("   (与未来5日收益的相关系数)")
    print("   " + "-" * 50)

    # 计算未来收益（作为预测目标）
    future_return_5d = df['close'].pct_change(5).shift(-5)
    df['target'] = future_return_5d  # 保存为目标列

    correlations = {}
    for factor in factor_list:
        corr = df[factor].corr(future_return_5d)
        correlations[factor] = corr

        # 判断相关性强度
        if abs(corr) > 0.1:
            strength = "强"
        elif abs(corr) > 0.05:
            strength = "中"
        else:
            strength = "弱"

        print(f"   {factor:20s}: {corr:7.4f}  ({strength})")

    # 找出最好的因子
    best_factor = max(correlations, key=lambda k: abs(correlations[k]))
    print(f"\n   🏆 最佳因子: {best_factor} (|IC| = {abs(correlations[best_factor]):.4f})")

    # 保存结果
    output_path = './analysis/factors_test_result.csv'
    os.makedirs('./analysis', exist_ok=True)
    df[['close'] + factor_list + ['target']].to_csv(output_path)
    print(f"\n5. 结果已保存到: {output_path}")

    print("\n" + "=" * 60)
    print("✓ 测试完成！")
    print("\n下一步:")
    print("1. 运行完整因子挖掘: rdagent fin_factor")
    print("2. 或训练预测模型: python train_model.py")
    print("=" * 60)

    return df


def visualize_factors():
    """可视化因子"""
    try:
        import matplotlib.pyplot as plt

        # 检查测试结果文件
        result_file = './analysis/factors_test_result.csv'
        if not os.path.exists(result_file):
            print("请先运行 test_factors() 生成测试结果")
            return

        df = pd.read_csv(result_file, index_col=0, parse_dates=True)

        # 只显示最近一年的数据
        df_recent = df.last('365D')

        # 创建子图
        fig, axes = plt.subplots(4, 2, figsize=(16, 12))
        fig.suptitle('英伟达因子可视化', fontsize=16, fontweight='bold')

        # 价格
        axes[0, 0].plot(df_recent.index, df_recent['close'], color='#76B900', linewidth=2)
        axes[0, 0].set_title('股价')
        axes[0, 0].set_ylabel('价格 ($)')
        axes[0, 0].grid(True, alpha=0.3)

        # GPU 动量
        axes[0, 1].plot(df_recent.index, df_recent['gpu_momentum'])
        axes[0, 1].set_title('GPU 动量因子')
        axes[0, 1].axhline(y=0, color='r', linestyle='--', alpha=0.5)
        axes[0, 1].grid(True, alpha=0.3)

        # 波动率调整收益
        axes[1, 0].plot(df_recent.index, df_recent['vol_adj_return'])
        axes[1, 0].set_title('波动率调整收益')
        axes[1, 0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
        axes[1, 0].grid(True, alpha=0.3)

        # 量价背离
        axes[1, 1].plot(df_recent.index, df_recent['pv_divergence'])
        axes[1, 1].set_title('量价背离')
        axes[1, 1].axhline(y=0, color='r', linestyle='--', alpha=0.5)
        axes[1, 1].grid(True, alpha=0.3)

        # 趋势强度
        axes[2, 0].plot(df_recent.index, df_recent['trend_strength'])
        axes[2, 0].set_title('趋势强度 (ADX)')
        axes[2, 0].axhline(y=25, color='r', linestyle='--', alpha=0.5, label='强趋势阈值')
        axes[2, 0].grid(True, alpha=0.3)
        axes[2, 0].legend()

        # 均值回归
        axes[2, 1].plot(df_recent.index, df_recent['mean_reversion'])
        axes[2, 1].set_title('均值回归信号')
        axes[2, 1].axhline(y=2, color='r', linestyle='--', alpha=0.5, label='超买')
        axes[2, 1].axhline(y=-2, color='g', linestyle='--', alpha=0.5, label='超卖')
        axes[2, 1].axhline(y=0, color='gray', linestyle='-', alpha=0.3)
        axes[2, 1].grid(True, alpha=0.3)
        axes[2, 1].legend()

        # RSI
        axes[3, 0].plot(df_recent.index, df_recent['rsi'])
        axes[3, 0].set_title('RSI')
        axes[3, 0].axhline(y=70, color='r', linestyle='--', alpha=0.5, label='超买')
        axes[3, 0].axhline(y=30, color='g', linestyle='--', alpha=0.5, label='超卖')
        axes[3, 0].set_ylim([0, 100])
        axes[3, 0].grid(True, alpha=0.3)
        axes[3, 0].legend()

        # MACD
        axes[3, 1].plot(df_recent.index, df_recent['macd'])
        axes[3, 1].set_title('MACD')
        axes[3, 1].axhline(y=0, color='r', linestyle='--', alpha=0.5)
        axes[3, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        # 保存图表
        output_path = './analysis/factors_visualization.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\n因子可视化已保存到: {output_path}")

        plt.show()

    except ImportError:
        print("\n提示: 需要安装 matplotlib")
        print("运行: pip install matplotlib")


if __name__ == "__main__":
    import os

    # 运行测试
    df = test_factors()

    # 尝试可视化
    if df is not None:
        try:
            visualize_factors()
        except:
            pass
