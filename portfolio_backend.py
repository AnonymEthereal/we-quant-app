# 导入WindPy（必需）
try:
    from WindPy import w

    WIND_AVAILABLE = True
    print("WindPy已安装，可以使用实时数据")
except ImportError:
    print("错误：WindPy未安装，无法运行投资组合算法")
    print("请先安装WindPy: pip install WindPy")
    raise ImportError("WindPy是必需的依赖包")

import pandas as pd
import numpy as np
import cvxpy as cp
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import warnings
import time
import logging
from functools import wraps

warnings.filterwarnings('ignore')

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def wind_retry(max_retries=3, delay=2):
    """WindPy操作重试装饰器"""

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    logger.warning(f"WindPy操作失败 (尝试 {attempt + 1}/{max_retries}): {e}")
                    if attempt < max_retries - 1:
                        time.sleep(delay)
                        # 重新连接WindPy
                        if WIND_AVAILABLE:
                            try:
                                w.stop()
                                time.sleep(1)
                                w.start()
                                logger.info("重新连接WindPy")
                            except:
                                pass
                    else:
                        logger.error(f"WindPy操作最终失败: {e}")
                        raise
            return None

        return wrapper

    return decorator


class BlackLittermanPortfolio:
    def __init__(self, initial_capital=1000000, transaction_cost=0.001, risk_free_rate=0.03, max_stocks=10):
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.risk_free_rate = risk_free_rate
        self.max_stocks = max_stocks  # 最大持仓股票数量
        self.cash = initial_capital
        self.positions = {}
        self.trade_history = []
        self.wind_available = WIND_AVAILABLE  # 使用实例变量

        if self.wind_available:
            try:
                # 检查w对象是否有start方法，避免WindPy未安装时出错
                if hasattr(w, 'start'):
                    w.start()
                    logger.info("WindPy连接成功")
                else:
                    logger.warning("WindPy对象没有start方法，使用模拟数据")
                    self.wind_available = False
            except Exception as e:
                logger.error(f"WindPy连接失败: {e}")
                self.wind_available = False  # 直接修改实例变量

    def print_progress(self, current, total, prefix="", suffix="", length=50):
        """打印进度条"""
        percent = current / total
        filled_length = int(length * percent)
        bar = '█' * filled_length + '-' * (length - filled_length)
        print(f'\r{prefix} |{bar}| {current}/{total} {suffix}', end='', flush=True)
        if current == total:
            print()

    @wind_retry(max_retries=3, delay=5)
    def fetch_hs300_data_optimized(self, start_date, end_date):
        """优化的WindPy数据获取 - 批量处理"""
        if not WIND_AVAILABLE:
            raise RuntimeError("WindPy不可用，无法获取数据")

        logger.info("从Wind获取沪深300成分股数据（优化版）...")

        try:
            # 获取沪深300成分股
            sector_data = w.wset("sectorconstituent", f"date={end_date};sectorid=1000000090000000")
            if sector_data.ErrorCode != 0:
                logger.error(f"获取沪深300成分股失败: {sector_data.ErrorCode}")
                raise RuntimeError(f"无法获取沪深300成分股列表，错误码: {sector_data.ErrorCode}")

            hs300_codes = sector_data.Data[1]
            logger.info(f"获取 {len(hs300_codes)} 只沪深300成分股")

            # 分批处理，每批50只股票
            batch_size = 50
            all_returns_data = {}
            all_prices_data = {}

            for batch_start in range(0, len(hs300_codes), batch_size):
                batch_end = min(batch_start + batch_size, len(hs300_codes))
                batch_codes = hs300_codes[batch_start:batch_end]

                logger.info(f"处理批次 {batch_start // batch_size + 1}/{(len(hs300_codes) - 1) // batch_size + 1}")

                # 批量获取数据
                codes_str = ",".join(batch_codes)
                batch_data = w.wsd(codes_str, "close", start_date, end_date, "PriceAdj=F")

                if batch_data.ErrorCode != 0:
                    logger.error(f"批量获取数据失败: {batch_data.ErrorCode}")
                    raise RuntimeError(f"无法从Wind获取数据，错误码: {batch_data.ErrorCode}")
                else:
                    # 处理批量数据
                    for i, code in enumerate(batch_codes):
                        try:
                            if i < len(batch_data.Data) and len(batch_data.Data[i]) > 0:
                                prices = batch_data.Data[i]
                                dates = batch_data.Times

                                # 计算收益率
                                returns = []
                                for j in range(1, len(prices)):
                                    if prices[j - 1] and prices[j - 1] != 0:
                                        ret = (prices[j] - prices[j - 1]) / prices[j - 1]
                                        returns.append(ret)
                                    else:
                                        returns.append(0)

                                if len(returns) == len(dates) - 1:
                                    all_returns_data[code] = returns
                                    all_prices_data[code] = prices[1:]
                        except Exception as e:
                            logger.warning(f"处理{code}数据失败: {e}")
                            continue

                # 批次间添加短暂延迟，避免对Wind服务器造成压力
                time.sleep(0.5)

            # 创建DataFrame
            if all_returns_data:
                all_dates = batch_data.Times[1:]  # 使用最后一批的日期
                returns_df = pd.DataFrame(all_returns_data, index=all_dates)
                prices_df = pd.DataFrame(all_prices_data, index=all_dates)

                # 处理缺失值
                returns_df = returns_df.fillna(0)
                prices_df = prices_df.fillna(method='ffill').fillna(0)

                logger.info(f"成功获取 {len(returns_df.columns)} 只股票的数据")
                return returns_df, prices_df
            else:
                logger.error("未能获取任何股票数据")
                raise RuntimeError("无法获取沪深300成分股数据")

        except Exception as e:
            logger.error(f"数据获取失败: {e}")
            raise RuntimeError(f"数据获取失败: {e}")

    def _process_single_stock_data(self, code, price_data, returns_data, prices_data):
        """处理单只股票数据"""
        try:
            if price_data.ErrorCode != 0 or len(price_data.Data[0]) == 0:
                return

            dates = price_data.Times
            prices = price_data.Data[0]

            # 计算日收益率
            returns = []
            for i in range(1, len(prices)):
                if prices[i - 1] and prices[i - 1] != 0:
                    ret = (prices[i] - prices[i - 1]) / prices[i - 1]
                    returns.append(ret)
                else:
                    returns.append(0)

            if len(returns) == len(dates) - 1:
                returns_data[code] = returns
                prices_data[code] = prices[1:]

        except Exception as e:
            logger.warning(f"处理{code}数据失败: {e}")

    def fetch_hs300_data(self, start_date, end_date):
        """从Wind获取沪深300成分股数据 - 保持原有接口"""
        return self.fetch_hs300_data_optimized(start_date, end_date)

        print("从Wind获取沪深300成分股数据...")

        # 获取沪深300成分股
        hs300_codes = w.wset("sectorconstituent", f"date={end_date};sectorid=1000000090000000").Data[1]
        print(f"获取 {len(hs300_codes)} 只沪深300成分股")

        # 获取日收益率数据
        returns_data = {}
        prices_data = {}

        total_stocks = len(hs300_codes)

        for idx, code in enumerate(hs300_codes):
            self.print_progress(idx + 1, total_stocks, prefix="下载数据", suffix=f"{code}")

            try:
                # 获取复权价格
                price_data = w.wsd(code, "close", start_date, end_date, "PriceAdj=F")
                if price_data.ErrorCode != 0 or len(price_data.Data[0]) == 0:
                    continue

                dates = price_data.Times
                prices = price_data.Data[0]

                # 计算日收益率
                returns = []
                for i in range(1, len(prices)):
                    if prices[i - 1] and prices[i - 1] != 0:
                        ret = (prices[i] - prices[i - 1]) / prices[i - 1]
                        returns.append(ret)
                    else:
                        returns.append(0)

                if len(returns) == len(dates) - 1:
                    returns_data[code] = returns
                    prices_data[code] = prices[1:]

            except Exception as e:
                print(f"\n获取{code}数据失败: {e}")
                continue

        print()

        # 创建DataFrame
        if returns_data:
            all_dates = dates[1:]
            returns_df = pd.DataFrame(returns_data, index=all_dates)
            prices_df = pd.DataFrame(prices_data, index=all_dates)

            # 处理缺失值
            returns_df = returns_df.fillna(0)
            prices_df = prices_df.fillna(method='ffill').fillna(0)

            print(f"成功获取 {len(returns_df.columns)} 只股票的数据")

            return returns_df, prices_df
        else:
            print("未能获取任何数据")
            raise RuntimeError("无法获取沪深300成分股数据")

    # 模拟数据生成函数已删除 - 现在必须使用真实Wind数据

    def clean_data(self, returns_df, prices_df, min_trading_days=30):
        """清洗数据"""
        print("清洗数据...")
        valid_days = (returns_df != 0).sum()
        valid_stocks = valid_days[valid_days >= min_trading_days].index

        print(f"数据清洗: {len(returns_df.columns)} -> {len(valid_stocks)} 只股票")

        returns_clean = returns_df[valid_stocks].copy()
        prices_clean = prices_df[valid_stocks].copy()

        return returns_clean, prices_clean

    def get_trading_dates(self, returns_df, rebalance_freq='W'):
        """获取调仓日期"""
        print("确定调仓日期...")
        trading_dates = returns_df.index

        print(f"数据时间范围: {trading_dates[0].strftime('%Y-%m-%d')} 到 {trading_dates[-1].strftime('%Y-%m-%d')}")
        print(f"总交易日数量: {len(trading_dates)}")

        if rebalance_freq == 'W':
            rebalance_dates = []
            current_week = None
            for date in trading_dates:
                week = date.isocalendar()[1]
                if week != current_week:
                    if current_week is not None:
                        rebalance_dates.append(last_date)
                    current_week = week
                    last_date = date
            if len(trading_dates) > 0 and trading_dates[-1] not in rebalance_dates:
                rebalance_dates.append(trading_dates[-1])
            rebalance_dates = pd.DatetimeIndex(rebalance_dates)
        else:
            rebalance_dates = trading_dates[::7]

        print(f"调仓日期数量: {len(rebalance_dates)}")
        if len(rebalance_dates) > 0:
            print(f"调仓日期示例: {[d.strftime('%Y-%m-%d') for d in rebalance_dates[:5]]}")
        return rebalance_dates

    def calculate_prior_returns(self, returns_df):
        """计算先验收益率"""
        # 使用历史收益率作为先验，增加收益预期
        prior_returns = returns_df.mean().values * 252  # 年化收益率
        return prior_returns
    
    # def generate_views(self, returns_df, current_date, view_confidence=0.7):
    #
    #     n_assets = len(returns_df.columns)
    #     recent_data = returns_df[returns_df.index <= current_date].tail(20)
    #
    #     if len(recent_data) == 0:
    #         return np.zeros(min(20, n_assets)), np.eye(min(20, n_assets)), np.eye(min(20, n_assets)) * 0.1
    #
    #     # 使用近期表现较好的股票
    #     recent_performance = recent_data.mean()
    #     top_stocks = recent_performance.nlargest(min(20, n_assets)).index
    #
    #     # 观点收益率
    #     view_returns = np.zeros(min(20, n_assets))
    #     P = np.zeros((len(top_stocks), n_assets))
    #
    #     for i, stock in enumerate(top_stocks):
    #         idx = list(returns_df.columns).index(stock)
    #         P[i, idx] = 1
    #         view_returns[i] = recent_performance[stock] * 252 * 1.2
    #
    #     omega = np.diag(np.ones(len(top_stocks)) * (1 - view_confidence))
    #
    #     return view_returns, P, omega

    def generate_views(self, returns_df, current_date, view_confidence=0.7):
        n_assets = len(returns_df.columns)
        # 获取近期数据
        recent_data = returns_df[returns_df.index <= current_date].tail(20)

        if len(recent_data) == 0:
            return np.zeros(min(20, n_assets)), np.eye(min(20, n_assets)), np.eye(min(20, n_assets)) * 0.1

        factor_scores = {}
        shadow_performance = recent_data.mean()
        def safe_float(x):
            if isinstance(x, str):
                return 0.0 if x.strip() in ["-", "N/A", ""] else float(x)
            return float(x) if x is not None else 0.0

        for stock in returns_df.columns:
            run_complex_analysis = False
            if run_complex_analysis:

                # 基本面因子、技术面因子、宏观面因子
                roe = w.wsd(stock, "roe", "ED-20D", current_date, "Period=Y").Data[0][-1]
                pe_ttm = w.wsd(stock, "pe_ttm", "ED-20D", current_date, "").Data[0][-1]
                ep = 1 / pe_ttm if pe_ttm > 0 else 0
                revenue_yoy = w.wsd(stock, "revenue_yoy", "ED-20D", current_date, "").Data[0][-1]
                credit_growth = 0.1
                boll_score = 0.5
                momentum_20 = 0.0

                # 情绪面因子
                north_funds_net = w.wsd(stock, "north_funds_net", "ED-20D", current_date, "").Data[0][-1]
                turn = w.wsd(stock, "turn", "ED-20D", current_date, "").Data[0][-1]
                turn_5d = w.wsd(stock, "turn", "ED-5D", current_date, "").Data[0][-1]
                turn_chg = turn_5d - turn

                # 加权公式
                score = (
                        0.3 * (roe + ep + revenue_yoy) +
                        0.25 * (north_funds_net + turn_chg) +
                        0.3 * (momentum_20 + boll_score) +
                        0.15 * (credit_growth)
                )
            else:
                score = shadow_performance.get(stock, 0)

            factor_scores[stock] = score

        # 选取 Top 20
        top_stocks = sorted(factor_scores.keys(), key=lambda x: factor_scores[x], reverse=True)[:min(20, n_assets)]

        view_returns = np.zeros(len(top_stocks))
        P = np.zeros((len(top_stocks), n_assets))

        for i, stock in enumerate(top_stocks):
            idx = list(returns_df.columns).index(stock)
            P[i, idx] = 1
            view_returns[i] = factor_scores[stock] * 252 * 1.2

        omega = np.diag(np.ones(len(top_stocks)) * (1 - view_confidence))

        return view_returns, P, omega

    # def generate_views(self, returns_df, current_date, model=None, view_confidence=0.7, lookback=60, horizon=1):
    #     """
    #     使用机器学习预测未来收益，生成Black-Litterman主观观点
    #     ---------------------------------------------------------
    #     returns_df: pd.DataFrame, 各股票每日收益率
    #     current_date: 当前日期（生成观点的时间）
    #     model: 外部机器学习模型（可选）
    #     view_confidence: 对观点的置信度（0~1）
    #     lookback: 训练窗口长度（默认60天）
    #     horizon: 预测未来几天收益（默认1天）
    #     """
    #     # 获取窗口内的数据
    #     recent_data = returns_df[returns_df.index <= current_date].tail(lookback)
    #     n_assets = len(returns_df.columns)
    #     if len(recent_data) < lookback / 2:
    #         # 数据不足，返回空观点
    #         return np.zeros(min(5, n_assets)), np.eye(min(5, n_assets)), np.eye(min(5, n_assets)) * 0.1
    #
    #     # 构造技术指标特征
    #     features = {}
    #     for col in recent_data.columns:
    #         r = recent_data[col].dropna()
    #         if len(r) < 20:
    #             continue
    #         features[col] = {
    #             'momentum_5d': r.tail(5).mean(),
    #             'momentum_20d': r.tail(20).mean(),
    #             'volatility_20d': r.tail(20).std(),
    #             'mean_reversion': r.tail(5).iloc[-1] - r.tail(20).mean(),
    #             'rsi_like': (r.tail(5).clip(lower=0).sum()) / (r.tail(5).abs().sum() + 1e-6)
    #         }
    #
    #     X = pd.DataFrame(features).T.fillna(0)
    #
    #     # 生成训练样本（内部拟合模式）
    #     if model is None:
    #         # 构造训练集（滚动窗口）
    #         X_train, y_train = [], []
    #         for i in range(lookback - horizon - 1):
    #             # 取一个20天的训练窗口
    #             if i + horizon >= len(recent_data):
    #                 break
    #             window = recent_data.iloc[i:i + 20]
    #             # 目标收益是未来 horizon 天的平均收益（防止越界）
    #             next_window = recent_data.iloc[i + 1:i + horizon + 1]
    #             next_return = next_window.mean().mean() if len(next_window) > 0 else 0
    #
    #             feats = {
    #                 'momentum_5d': window.tail(5).mean().mean(),
    #                 'momentum_20d': window.mean().mean(),
    #                 'volatility_20d': window.std().mean(),
    #                 'mean_reversion': window.tail(5).iloc[-1].mean() - window.mean().mean(),
    #                 'rsi_like': (window.tail(5).clip(lower=0).sum().mean()) / (window.tail(5).abs().sum().mean() + 1e-6)
    #             }
    #             X_train.append(list(feats.values()))
    #             y_train.append(next_return)
    #         X_train, y_train = np.array(X_train), np.array(y_train)
    #
    #         # 标准化与建模
    #         scaler = StandardScaler()
    #         X_train_scaled = scaler.fit_transform(X_train)
    #
    #         rf = RandomForestRegressor(
    #             n_estimators=200, max_depth=4, random_state=42
    #         )
    #         rf.fit(X_train_scaled, y_train)
    #
    #         # 对当前特征预测
    #         X_scaled = scaler.transform(X)
    #         predicted_returns = rf.predict(X_scaled)
    #
    #     else:
    #         # 使用外部模型预测
    #         predicted_returns = model.predict(X)
    #
    #     # 构造主观观点矩阵
    #     predicted_series = pd.Series(predicted_returns, index=X.index)
    #     top_stocks = predicted_series.nlargest(min(10, len(predicted_series))).index
    #
    #     P = np.zeros((len(top_stocks), n_assets))
    #     view_returns = np.zeros(len(top_stocks))
    #     for i, stock in enumerate(top_stocks):
    #         idx = list(returns_df.columns).index(stock)
    #         P[i, idx] = 1
    #         view_returns[i] = predicted_series[stock] * 252  # 年化收益
    #
    #     omega = np.diag(np.ones(len(top_stocks)) * (1 - view_confidence))
    #     return view_returns, P, omega

    def black_litterman_model(self, returns_df, current_date, tau=0.05):
        """Black-Litterman模型"""
        if len(returns_df) < 30:
            return np.zeros(len(returns_df.columns)), np.eye(len(returns_df.columns))

        prior_returns = self.calculate_prior_returns(returns_df)
        cov_matrix = returns_df.cov().values * 252  # 年化协方差矩阵
        cov_matrix += np.eye(cov_matrix.shape[0]) * 1e-6

        Q, P, omega = self.generate_views(returns_df, current_date)

        if P.shape[1] != len(prior_returns):
            P_adjusted = np.zeros((P.shape[0], len(prior_returns)))
            min_cols = min(P.shape[1], len(prior_returns))
            P_adjusted[:, :min_cols] = P[:, :min_cols]
            P = P_adjusted

        try:
            M = tau * P @ cov_matrix @ P.T + omega
            if np.linalg.matrix_rank(M) < M.shape[0]:
                M += np.eye(M.shape[0]) * 1e-8

            if len(Q) != len(P @ prior_returns):
                Q = Q[:len(P @ prior_returns)]

            posterior_returns = prior_returns + tau * cov_matrix @ P.T @ np.linalg.inv(M) @ (Q - P @ prior_returns)
        except Exception as e:
            print(f"Black-Litterman计算失败: {e}，使用先验收益率")
            posterior_returns = prior_returns

        return posterior_returns, cov_matrix

    def portfolio_optimization(self, expected_returns, cov_matrix, current_prices, stock_codes, max_leverage=0.95):
        """投资组合优化 - 限制持仓股票数量不超过10只"""
        n_assets = len(expected_returns)

        # 过滤无效股票
        valid_indices = (current_prices > 0) & (~np.isnan(expected_returns))
        if not np.any(valid_indices):
            return np.zeros(n_assets, dtype=int), np.zeros(n_assets)

        # 获取有效股票的索引
        valid_indices_list = np.where(valid_indices)[0]
        expected_returns_valid = expected_returns[valid_indices]
        cov_matrix_valid = cov_matrix[valid_indices][:, valid_indices]
        current_prices_valid = current_prices[valid_indices]
        stock_codes_valid = [stock_codes[i] for i in valid_indices_list]

        n_valid_assets = len(expected_returns_valid)

        # 如果有效股票数量超过限制，选择预期收益率最高的股票
        if n_valid_assets > self.max_stocks:
            # 选择预期收益率最高的股票
            top_indices = np.argsort(expected_returns_valid)[-self.max_stocks:]

            # 只保留这些股票
            expected_returns_selected = expected_returns_valid[top_indices]
            cov_matrix_selected = cov_matrix_valid[top_indices][:, top_indices]
            current_prices_selected = current_prices_valid[top_indices]
            selected_indices = [valid_indices_list[i] for i in top_indices]  # 原始索引

            # print(f" 选择预期收益率最高的 {len(expected_returns_selected)} 只股票进行优化") # 此行可按需开启
            n_selected_assets = len(expected_returns_selected)
        else:
            expected_returns_selected = expected_returns_valid
            cov_matrix_selected = cov_matrix_valid
            current_prices_selected = current_prices_valid
            selected_indices = valid_indices_list
            n_selected_assets = n_valid_assets

        if n_selected_assets == 0:
            return np.zeros(n_assets, dtype=int), np.zeros(n_assets)

        # 连续优化
        w = cp.Variable(n_selected_assets)
        objective = cp.Maximize(w.T @ expected_returns_selected - 0.5 * cp.quad_form(w, cov_matrix_selected))
        constraints = [cp.sum(w) <= max_leverage, w >= 0, w <= 0.1]  # 单只股票权重限制10%
        prob = cp.Problem(objective, constraints)

        try:
            prob.solve()
            if w.value is None:
                w_continuous = np.ones(n_selected_assets) / n_selected_assets
            else:
                w_continuous = w.value
        except Exception as e:
            print(f" 优化器失败: {e}. 使用均等权重.")
            w_continuous = np.ones(n_selected_assets) / n_selected_assets

        # 转换为整数手数
        # **重要**：这里的总价值应该是当前 *总资产*，而不只是现金
        total_assets_value = self.cash
        for code, position in self.positions.items():
            if code in stock_codes:
                idx = list(stock_codes).index(code)
                if current_prices[idx] > 0:
                    total_assets_value += position * current_prices[idx] * 100

        asset_values = w_continuous * total_assets_value * max_leverage

        min_investment = 100
        # 仅对 > 0 的权重应用最小投资
        positive_weights = asset_values > 1e-5
        if np.any(positive_weights):
            asset_values[positive_weights] = np.maximum(asset_values[positive_weights], min_investment)

        total_allocated = np.sum(asset_values)

        # 如果分配总额超过可用资金，按比例缩放
        if total_allocated > total_assets_value * max_leverage:
            asset_values = asset_values * (total_assets_value * max_leverage) / total_allocated

        # 计算手数
        shares = np.floor(asset_values / (current_prices_selected * 100)).astype(int)

        # 确保总投资不超过总资金 (您的逻辑)
        total_invested = np.sum(shares * current_prices_selected * 100)
        while total_invested > total_assets_value * max_leverage:
            shares = np.floor(shares * 0.95).astype(int)
            total_invested = np.sum(shares * current_prices_selected * 100)
            if total_invested == 0:
                break

        weights = (shares * current_prices_selected * 100) / total_assets_value if total_assets_value > 0 else 0

        # 映射回原始维度
        full_shares = np.zeros(n_assets, dtype=int)
        full_weights = np.zeros(n_assets)

        # 将选中的股票映射回原始数组
        for i, original_idx in enumerate(selected_indices):
            full_shares[original_idx] = shares[i]
            full_weights[original_idx] = weights[i]

        return full_shares, full_weights

    def execute_rebalancing(self, shares, prices, stock_codes, trade_date):
        """执行调仓 - [!!已修复现金管理逻辑!!]"""

        target_positions = {}
        selected_stocks = []
        for i, code in enumerate(stock_codes):
            if shares[i] > 0:
                target_positions[code] = shares[i]
                selected_stocks.append((code, shares[i] * prices[i] * 100))

        # 检查持仓股票数量是否超过限制 (您的原始逻辑)
        if len(target_positions) > self.max_stocks:
            print(f" 警告: 目标持仓股票数量 {len(target_positions)} 超过限制 {self.max_stocks}")
            selected_stocks.sort(key=lambda x: x[1], reverse=True)
            target_positions = {code: target_positions[code] for code, _ in selected_stocks[:self.max_stocks]}
            print(f" 已调整为持仓价值最大的 {self.max_stocks} 只股票")

        trades = []
        total_transaction_cost = 0
        net_cash_flow = 0  # 核心修复：用于跟踪买卖的净现金流

        # 1. 卖出不再需要的股票
        for code in list(self.positions.keys()):
            if code not in target_positions:
                if code in stock_codes:
                    idx = list(stock_codes).index(code)
                    trade_shares = -self.positions[code]  # 负数代表卖出
                    trade_value = abs(trade_shares) * prices[idx] * 100
                    trade_cost = trade_value * self.transaction_cost

                    total_transaction_cost += trade_cost
                    net_cash_flow += trade_value  # 卖出，现金流入

                    trades.append({
                        'date': trade_date.strftime('%Y-%m-%d'),
                        'stock': str(code),
                        'shares': int(trade_shares),
                        'price': float(prices[idx]),
                        'value': float(trade_value),
                        'cost': float(trade_cost)
                    })

        # 2. 调整和买入新股票
        for code in target_positions:
            target_shares = target_positions[code]
            current_shares = self.positions.get(code, 0)
            trade_shares = target_shares - current_shares

            if trade_shares != 0 and code in stock_codes:
                idx = list(stock_codes).index(code)
                trade_value = abs(trade_shares) * prices[idx] * 100
                trade_cost = trade_value * self.transaction_cost

                total_transaction_cost += trade_cost

                if trade_shares > 0:  # 买入
                    net_cash_flow -= trade_value  # 买入，现金流出
                else:  # 卖出（减少持仓）
                    net_cash_flow += trade_value  # 卖出，现金流入

                trades.append({
                    'date': trade_date.strftime('%Y-%m-%d'),
                    'stock': str(code),
                    'shares': int(trade_shares),
                    'price': float(prices[idx]),
                    'value': float(trade_value),
                    'cost': float(trade_cost)
                })

        # 3. 更新持仓和现金
        self.positions = target_positions
        # 核心修复：根据净现金流和交易成本更新现金
        self.cash = self.cash + net_cash_flow - total_transaction_cost

        # 4. 计算新的总资产 (现在是正确的)
        new_portfolio_value = 0
        for code, shares_in_lots in self.positions.items():
            if code in stock_codes:
                idx = list(stock_codes).index(code)
                if prices[idx] > 0:
                    new_portfolio_value += shares_in_lots * prices[idx] * 100

        # 总资产 = 股票市值 + 更新后的现金
        total_assets = new_portfolio_value + self.cash

        return trades, total_transaction_cost, total_assets

    def calculate_performance_metrics(self, daily_values, dates, trades):
        """计算绩效指标"""
        if len(daily_values) < 2:
            return {
                'total_return': 0,
                'annual_return': 0, 'annual_volatility': 0,
                'sharpe_ratio': 0,
                'max_drawdown': 0, 'calmar_ratio': 0, 'turnover_rate': 0
            }

        # 计算日收益率
        daily_returns = []
        for i in range(1, len(daily_values)):
            if daily_values[i - 1] > 0:
                daily_return = (daily_values[i] - daily_values[i - 1]) / daily_values[i - 1]
                daily_returns.append(daily_return)

        if len(daily_returns) == 0:
            return {
                'total_return': 0,
                'annual_return': 0, 'annual_volatility': 0,
                'sharpe_ratio': 0,
                'max_drawdown': 0, 'calmar_ratio': 0, 'turnover_rate': 0
            }

        daily_returns = pd.Series(daily_returns)

        # 总收益率
        total_return = (daily_values[-1] - self.initial_capital) / self.initial_capital

        # 年化收益率
        trading_days = len(daily_returns)
        if trading_days > 0:
            annual_return = (1 + total_return) ** (252 / trading_days) - 1
        else:
            annual_return = 0

        # 年化波动率
        if len(daily_returns) > 1:
            annual_volatility = daily_returns.std() * np.sqrt(252)
        else:
            annual_volatility = 0

        # 年化夏普比率
        if annual_volatility > 0:
            sharpe_ratio = (annual_return - self.risk_free_rate) / annual_volatility
        else:
            sharpe_ratio = 0

        # 最大回撤
        cumulative = (1 + daily_returns).cumprod()
        peak = cumulative.expanding().max()
        drawdown = (cumulative - peak) / peak
        max_drawdown = drawdown.min() if len(drawdown) > 0 else 0

        # Calmar比率
        if max_drawdown < 0:
            calmar_ratio = annual_return / abs(max_drawdown)
        else:
            calmar_ratio = 0

        # 换手率
        total_trade_value = sum([trade['value'] for trade in trades])
        avg_portfolio_value = np.mean(daily_values)
        if avg_portfolio_value > 0:
            turnover_rate = total_trade_value / avg_portfolio_value
        else:
            turnover_rate = 0

        return {
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar_ratio,
            'turnover_rate': turnover_rate
        }

    def run_backtest(self, start_date, end_date, rebalance_freq='W', max_leverage=0.95):
        """运行回测 - [!!已修复回测循环逻辑!!]"""
        print("获取数据...")
        returns_df, prices_df = self.fetch_hs300_data(start_date, end_date)

        # 数据清洗
        returns_df, prices_df = self.clean_data(returns_df, prices_df)

        if len(returns_df.columns) == 0:
            print("没有足够的数据进行回测")
            return None

        stock_codes = returns_df.columns.tolist()  # 转换为列表

        # 获取调仓日期
        rebalance_dates = self.get_trading_dates(returns_df, rebalance_freq)

        # 记录每日组合价值
        all_dates = returns_df.index
        daily_values_list = []  # 修复：使用列表动态添加
        all_trades = []

        print("开始回测...")
        print(f"初始现金: {self.cash:,.0f}")
        print(f"初始持仓: {self.positions}")

        # 将调仓日转换为集合以便快速查找
        rebalance_dates_set = set(rebalance_dates)

        print(f"调仓日期数量: {len(rebalance_dates)}, 示例: {[d.strftime('%Y-%m-%d') for d in rebalance_dates[:5]]}")
        print(f"总交易日数量: {len(all_dates)}, 示例: {[d.strftime('%Y-%m-%d') for d in all_dates[:5]]}")

        # 修复：采用按天推进的事件驱动循环
        rebalance_count = 0
        for i, date in enumerate(all_dates):
            # 检查今天是否为调仓日
            if date in rebalance_dates_set:
                rebalance_count += 1
                print(f"\n[调仓日 #{rebalance_count}: {date.strftime('%Y-%m-%d')}]")
            else:
                # 每10天打印一次非调仓日信息
                if i % 10 == 0:
                    print(f"非调仓日: {date.strftime('%Y-%m-%d')}")

                historical_data = returns_df[returns_df.index <= date]
                if len(historical_data) < 30:
                    print(" 历史数据不足，跳过此调仓期")
                else:
                    expected_returns, cov_matrix = self.black_litterman_model(historical_data, date)

                    # 获取当前价格
                    current_prices = []
                    for code in stock_codes:
                        if code in prices_df.columns and date in prices_df.index:
                            current_prices.append(prices_df.loc[date, code])
                        else:
                            current_prices.append(0)
                    current_prices = np.array(current_prices)

                    print(
                        f"  当前价格统计: 非零价格数量 = {np.sum(current_prices > 0)}, 平均价格 = {np.mean(current_prices[current_prices > 0]):.2f}")

                    if np.all(current_prices == 0):
                        print(" 所有股票价格为0，跳过")
                    else:
                        shares, weights = self.portfolio_optimization(
                            expected_returns,
                            cov_matrix, current_prices, stock_codes, max_leverage
                        )

                        print(f"  优化结果: 总手数 = {np.sum(shares)}, 非零持仓数量 = {np.sum(shares > 0)}")

                        # 执行调仓 - self.cash 和 self.positions在此更新
                        # (调用已修复的 execute_rebalancing)
                        trades, transaction_cost, total_assets = self.execute_rebalancing(
                            shares, current_prices,
                            stock_codes, date
                        )
                        print(
                            f"  调仓执行: 交易数量 = {len(trades)}, 交易成本 = {transaction_cost:.2f}, 总资产 = {total_assets:.2f}")
                        all_trades.extend(trades)

            # 修复：无论是否调仓，每天都必须计算当日的组合净值
            # 净值 = 当日现金 + (当日持仓 * 当日收盘价)
            current_portfolio_value = self.cash
            for code, position in self.positions.items():
                if code in stock_codes and date in prices_df.index:
                    # 确保使用当天的价格
                    today_price = prices_df.loc[date, code]
                    if today_price > 0:
                        current_portfolio_value += position * today_price * 100

            daily_values_list.append(current_portfolio_value)

            # 调试信息：每10天打印一次组合价值
            if len(daily_values_list) % 10 == 0:
                print(
                    f"  日期 {date.strftime('%Y-%m-%d')}: 组合价值 = {current_portfolio_value:,.0f}, 现金 = {self.cash:,.0f}")

        print("\n回测完成，计算绩效指标...")

        # 计算绩效指标
        performance_metrics = self.calculate_performance_metrics(daily_values_list, all_dates, all_trades)

        # 准备返回结果 - 保持您原有的接口
        results = {
            'initial_capital': float(self.initial_capital),
            'final_value': float(daily_values_list[-1]) if daily_values_list else float(self.initial_capital),
            'total_return': float(performance_metrics['total_return']),
            'annual_return': float(performance_metrics['annual_return']),
            'annual_volatility': float(performance_metrics['annual_volatility']),
            'sharpe_ratio': float(performance_metrics['sharpe_ratio']),
            'max_drawdown': float(performance_metrics['max_drawdown']),
            'calmar_ratio': float(performance_metrics['calmar_ratio']),
            'turnover_rate': float(performance_metrics['turnover_rate']),
            'daily_values': [float(value) for value in daily_values_list],
            'dates': [date.strftime('%Y-%m-%d') for date in all_dates],
            'trades': all_trades,
            'final_positions': {str(k): int(v) for k, v in self.positions.items()},
            'final_cash': float(self.cash)
        }

        # 打印结果摘要
        print(f"\n=== 回测结果摘要 ===")
        print(f"初始资金: {self.initial_capital:,.0f}")
        print(f"最终价值: {results['final_value']:,.0f}")
        print(f"总收益率: {results['total_return']:.2%}")
        print(f"年化收益率: {results['annual_return']:.2%}")
        print(f"年化波动率: {results['annual_volatility']:.2%}")
        print(f"夏普比率: {results['sharpe_ratio']:.3f}")
        print(f"最大回撤: {results['max_drawdown']:.2%}")
        print(f"换手率: {results['turnover_rate']:.2%}")

        return results