"""跨趋势策略的流式统计类（v90 流式回测框架用）。

来源：trowel/utility/cross_trend.py（2026-11-24 抽取副本）——该实现是
研究版 v85 与 trowel v81_r1 信号对齐认证（59=59）时的实测端语义载体，
本副本与其保持逐行为同源，差异仅两处：
1. 剔除 StrategyAccount（trowel 专属，研究侧回测有自己的账户体系）；
2. 剔除 trowel 专属 import（modules.portfolio / utility）。

研究侧原有一份早期流式实现 factor/streaming.py（604 行，缺 SarStat/
ShortChannelStat/量仓门/DailyStatManager，且无引用），自本文件起被本副本
取代（superseded）；历史文件按惯例保留不删。
"""
from collections import deque
from datetime import date
from enum import Enum

import numpy as np
from vnpy.trader.constant import Interval
from vnpy.trader.object import BarData, ContractData, TradeData


class SessionType(Enum):
    DAY = "DAY"  # 日盘 (通常 09:00 - 15:00)
    NIGHT = "NIGHT"  # 夜盘 (通常 21:00 - 次日凌晨)

class DailyStatItem:
    """单个逻辑交易日的日 K（OHLC Bar 引用 + 当日成交量 + 日终 OI）"""

    def __init__(self,
                 trading_date: date,
                 open_bar: BarData,
                 close_bar: BarData,
                 high_bar: BarData,
                 low_bar: BarData,
                 daily_volume: float,
                 daily_open_interest: float):
        self.trading_date: date = trading_date
        self.open_bar: BarData = open_bar
        self.close_bar: BarData = close_bar
        self.high_bar: BarData = high_bar
        self.low_bar: BarData = low_bar
        self.daily_volume: float = daily_volume
        # 日终 OI（逻辑交易日的最后一根 Bar 的 OI，不累加）
        self.daily_open_interest: float = daily_open_interest

    def get_bar_data(self) -> BarData:
        return BarData(symbol=self.open_bar.symbol,
                       exchange=self.open_bar.exchange,
                       datetime=self.close_bar.datetime,
                       interval=Interval.DAILY,
                       volume=self.daily_volume,
                       turnover=0,
                       open_interest=self.daily_open_interest,
                       open_price=self.open_bar.open_price,
                       high_price=self.high_bar.high_price,
                       low_price=self.low_bar.low_price,
                       close_price=self.close_bar.close_price,
                       gateway_name=self.open_bar.gateway_name, )

    def __str__(self) -> str:
        bar = self.get_bar_data()
        info = (
            f"[DailyStatItem]: "
            f"symbol: {bar.symbol}, "
            f"datetime: {bar.datetime}, "
            f"interval: {bar.interval}, "
            f"open: {bar.open_price}, "
            f"high: {bar.high_price}, "
            f"low: {bar.low_price}, "
            f"close: {bar.close_price}, "
            f"volume: {bar.volume}, "
            f"open_interest: {bar.open_interest}"
        )

        return info

class DailyStatManager:
    """
    用法：
        manager = DailyStatManager()
        for bar in bar_iter:
            daily = manager.on_bar(bar)
            if daily is not None:
                # daily 就是上一个（刚结束的）逻辑交易日的日线数据
                ...
        # 最后尚未完成的组不会产出（流式约定）
    """

    def __init__(self):
        self.daily_recorder: dict[date, bool] = {}
        self.daily_stat_list: list[DailyStatItem] = []

        self.current_trading_date: date | None = None
        self.tmp_open_bar: BarData | None = None
        self.tmp_high_bar: BarData | None = None
        self.tmp_low_bar: BarData | None = None
        self.tmp_close_bar: BarData | None = None
        self.tmp_daily_volume: float = 0.0
        self.tmp_daily_open_interest: float = 0.0

        self._group_day_session_date: date | None = None

    def get_last_daily_bar(self) -> BarData | None:
        if self.daily_stat_list:
            return self.daily_stat_list[-1].get_bar_data()
        else:
            return None

    def _handle_day_end(self) -> DailyStatItem | None:
        daily = DailyStatItem(
            self.current_trading_date,
            self.tmp_open_bar,
            self.tmp_close_bar,
            self.tmp_high_bar,
            self.tmp_low_bar,
            self.tmp_daily_volume,
            self.tmp_daily_open_interest,
        )
        self.current_trading_date = None
        self.tmp_open_bar = None
        self.tmp_high_bar = None
        self.tmp_low_bar = None
        self.tmp_close_bar = None
        self.tmp_daily_volume = 0.0
        self.tmp_daily_open_interest = 0.0
        if self.daily_recorder.get(daily.trading_date, False):
            return None
        else:
            self.daily_stat_list.append(daily)
            self.daily_recorder[daily.trading_date] = True
            return daily

    def update_daily_bar(self, bar: BarData) -> DailyStatItem | None:
        daily = DailyStatItem(
            bar.datetime.date(),
            bar,
            bar,
            bar,
            bar,
            bar.volume,
            bar.open_interest
        )
        if self.daily_recorder.get(daily.trading_date, False):
            return None
        else:
            self.daily_stat_list.append(daily)
            self.daily_recorder[daily.trading_date] = True
            return daily

    def update_bar(self, bar: BarData) -> DailyStatItem | None:
        """喂入 1 分钟 K 线；若该 Bar 开启了新的逻辑交易日，返回刚结束的
        上一个交易日的 DailyStatistic，否则返回 None。"""
        bar_date = bar.datetime.date()
        is_day = 8 <= bar.datetime.hour < 18
        completed: DailyStatItem | None = None

        if is_day:
            if self._group_day_session_date is None:
                # 确立本组（可能以夜盘开头）的正式交易日
                self._group_day_session_date = bar_date
                self.current_trading_date = bar_date
            elif bar_date != self._group_day_session_date:
                # 日盘日历日变化：上一交易日完成，开新组
                completed = self._handle_day_end()
                self._group_day_session_date = bar_date
                self.current_trading_date = bar_date
            # 同日日盘继续
        else:
            if self._group_day_session_date is not None:
                # 日盘结束后第一根夜盘朝向 Bar：上一交易日完成，开新组
                completed = self._handle_day_end()
                self._group_day_session_date = None

        if self.tmp_open_bar is None:
            self.tmp_open_bar = bar
        if self.tmp_high_bar is None or bar.high_price >= self.tmp_high_bar.high_price:
            self.tmp_high_bar = bar
        if self.tmp_low_bar is None or bar.low_price <= self.tmp_low_bar.low_price:
            self.tmp_low_bar = bar
        self.tmp_close_bar = bar
        self.tmp_daily_volume += bar.volume
        self.tmp_daily_open_interest = bar.open_interest

        return completed

    def __str__(self) -> str:
        info = (
            f"[DailyStatManager]: "
            f"daily_stat_list_size: {len(self.daily_stat_list)}, "
            f"prev_daily_stat_item: {self.daily_stat_list[-1] if self.daily_stat_list else None}, "
            f"tmp_open: {self.tmp_open_bar}, "
            f"tmp_high: {self.tmp_high_bar}, "
            f"tmp_low: {self.tmp_low_bar}, "
            f"tmp_close: {self.tmp_close_bar}, "
            f"tmp_daily_volume: {self.tmp_daily_volume}, "
            f"tmp_daily_open_interest: {self.tmp_daily_open_interest}"
        )

        return info

class RangeBreakoutStat:
    """通道压缩类日线指标的流式增量版。

    对齐 trix_vpt_research_v33 `_compute_daily_indicator` 的通道指标（未 shift 口径，
    即当日日线收线后的"信号层"值；执行层照旧由调用方在次日开盘前取用）：

    - channel_high / channel_low = rolling(channel_lookback).max/min
    - channel_width              = channel_high - channel_low
    - atr_channel                = TR 的 ewm(alpha=1/channel_lookback, adjust=False, min_periods=channel_lookback)
    - channel_compression        = channel_width / atr_channel
    - channel_compression_top_n  = compression 的 rolling(compression_lookback).quantile(compression_quantile)
    - is_channel_compression     = channel_compression <= channel_compression_top_n
    - channel_cum_ret            = close 的 pct_change(channel_lookback)

    语义约定（与 pandas 对齐）：
    - update_bar 只喂合成完毕的日线 Bar（trading_date 口径，夜盘归属次日）
    - 任一指标未过预热期时为 None（对应研究版 NaN）
    - is_channel_compression: bool | None；research 版中预热期该列为 False（NaN 比较），
      对策略条件的真假语义一致（falsy）
    - context_ready 等价于研究版 strict 列中关于该指标的 dropna 就绪标志
    """

    def __init__(self,
                 channel_lookback: int = 20,
                 compression_lookback: int = 60,
                 compression_quantile: float = 0.3):
        self.channel_lookback = channel_lookback
        self.compression_lookback = compression_lookback
        self.compression_quantile = compression_quantile

        self.bar_count = 0

        self.tr: float | None = None
        self.atr_channel: float | None = None
        self.channel_high: float | None = None
        self.channel_low: float | None = None
        self.channel_width: float | None = None
        self.channel_compression: float | None = None
        self.channel_compression_top_n: float | None = None
        self.is_channel_compression: bool | None = None
        self.channel_cum_ret: float | None = None

        self._prev_close: float | None = None
        self._tr_ema: float | None = None
        self._tr_count = 0
        self._high_window: deque[float] = deque(maxlen=channel_lookback)
        self._low_window: deque[float] = deque(maxlen=channel_lookback)
        self._close_window: deque[float] = deque(maxlen=channel_lookback + 1)
        self._compression_window: deque[float] = deque(maxlen=compression_lookback)

    @property
    def context_ready(self) -> bool:
        return self.is_channel_compression is not None

    def update_bar(self, bar: BarData):
        high = float(bar.high_price)
        low = float(bar.low_price)
        close = float(bar.close_price)

        # TR：Max(H-L, |H-前收|, |L-前收|)；首根无前收 → NaN(None)
        if self._prev_close is None:
            self.tr = None
        else:
            self.tr = max(high - low,
                          abs(high - self._prev_close),
                          abs(low - self._prev_close))
        self._prev_close = close

        if self.tr is not None:
            if self._tr_ema is None:
                self._tr_ema = self.tr
            else:
                alpha = 1.0 / self.channel_lookback
                self._tr_ema = (1.0 - alpha) * self._tr_ema + alpha * self.tr
            self._tr_count += 1
            if self._tr_count >= self.channel_lookback:
                self.atr_channel = self._tr_ema

        self._high_window.append(high)
        self._low_window.append(low)
        if len(self._high_window) == self.channel_lookback:
            self.channel_high = max(self._high_window)
            self.channel_low = min(self._low_window)
            self.channel_width = self.channel_high - self.channel_low

        if self.channel_high is not None and self.atr_channel is not None:
            self.channel_compression = self.channel_width / self.atr_channel
            self._compression_window.append(self.channel_compression)
            if len(self._compression_window) == self.compression_lookback:
                self.channel_compression_top_n = float(
                    np.quantile(list(self._compression_window),
                                self.compression_quantile,
                                method="linear")
                )

        if self.channel_compression_top_n is not None:
            self.is_channel_compression = bool(
                self.channel_compression <= self.channel_compression_top_n
            )

        self._close_window.append(close)
        if len(self._close_window) == self.channel_lookback + 1:
            self.channel_cum_ret = close / self._close_window[0] - 1

        self.bar_count += 1

    def __str__(self) -> str:
        info = (
            f"[RangeBreakoutStat]: "
            f"is_channel_compression: {self.is_channel_compression}, "
            f"channel_compression: {self.channel_compression}, "
            f"channel_compression_top_n: {self.channel_compression_top_n}, "
            f"channel_low: {self.channel_low}, "
            f"channel_high: {self.channel_high}, "
            f"channel_width: {self.channel_width}, "
            f"atr_channel: {self.atr_channel}, "
            f"channel_lookback: {self.channel_lookback}, "
            f"compression_lookback: {self.compression_lookback}, "
            f"compression_quantile: {self.compression_quantile}"
        )

        return info

class EmaPackCrossStat:
    """均线束三线全穿 EMA40 首次穿越信号机（流式增量版）。

    对齐 trix_vpt_research_v41 的 `EmaPackCrossStateMachine`（默认参数口径：
    min_regime_days=30、max_mixed_gap_days=None，即 v41 实际使用的配置）。

    - update_bar 喂合成完毕的日线 Bar：内部 O(1) 维护 EMA5/10/20/40
      （close 的 ewm(span=n, adjust=False)，与 v41 研究口径逐值等价，首根 Bar 即产值），
      随后用当日 EMA 值推进一次状态机。
    - breakup_today / breakdown_today：该这根日线 Bar 是否触发首次全上/全下 EMA40。
      口径映射：v41 在 T 日盘中读的是"T-1 日收盘后推进"的 flags；流式版在 T-1 日
      Bar 收线推进后 flags 即生效、T 日盘中稳定可读（下次日线收线才变化），语义一致。
    - 状态机纪元从首根喂入的 Bar 开始（计数器从零起算）。与 v41"从执行窗口起点开始
      推进"相比，仅首个片段内（预热历史残留的 run/mixed 计数）可能存在计数差异，
      且首个对侧穿越发生后各计数器清零、两纪元状态永久收敛；FG 全历史实证：
      计数差异 19 天但 breakup/breakdown 信号逐日完全一致。
      稳妥用法：启动时喂入尽可能长的预热历史；实盘首个片段的信号如需与回测严格
      对齐，可在首个对侧穿越发生前人工复核。
    - 状态字段名与 EmaPackCrossStateMachine 一一对应，便于对照。
    """

    EMA_SPANS = (5, 10, 20, 40, 60)  # v90 增补 ema60（绘图列；研究版 ema_60 同源）

    def __init__(self,
                 min_regime_days: int = 30,
                 max_mixed_gap_days: int | None = None,
                 arr_window_days: int = 30,
                 arr_tol_days: int | None = None):
        self.min_regime_days = min_regime_days
        self.max_mixed_gap_days = max_mixed_gap_days

        # 排列维持门（2026-11-27 新增，反转搏击实验 v17~v20 用）：
        # 滚动 arr_window_days 日窗口内，统计多头/空头排列的破损天数；
        # arr_tol_days=None 时功能关闭（bull/bear_arr_window_ok 恒 None，不影响既有读取方）；
        # 开启后判定 = 当日处于排列 ∧ 窗口内非排列天数 ≤ arr_tol_days
        # （即"排列维持 ≥ 窗口天数，容忍 M 日破损但最终继续维持"）；
        # 窗口未满时为 None（预热期 falsy 语义，同通道压缩的既有约定）。
        self.arr_window_days = arr_window_days
        self.arr_tol_days = arr_tol_days
        self.bull_arr_window_ok: bool | None = None
        self.bear_arr_window_ok: bool | None = None
        self._arr_bull_hist: deque = deque(maxlen=arr_window_days)
        self._arr_bear_hist: deque = deque(maxlen=arr_window_days)

        self.bar_count = 0

        self.ema5: float | None = None
        self.ema10: float | None = None
        self.ema20: float | None = None
        self.ema40: float | None = None

        self.pack_above_run_days = 0
        self.pack_below_run_days = 0
        self.pack_max_above_run_days = 0
        self.pack_max_below_run_days = 0
        self.pack_mixed_run_days = 0
        self.pack_prev_all_above = False
        self.pack_prev_all_below = False

        self.pack_breakdown_today = False
        self.pack_breakup_today = False

        self.ema_long_bull_days = 0
        self.ema_long_bear_days = 0

        self._ema_state: dict[int, float | None] = {span: None for span in self.EMA_SPANS}

    @property
    def context_ready(self) -> bool:
        """数据可用性标志（不涉及信号状态）：EMA5/10/20/40 均已可产值。

        与其他 stat 类的惯例一致（关键输出非 None 即 ready）。本类 EMA 以首根
        日线 Bar 的收盘为种子，与研究端 ewm(span=n, adjust=False) 无 min_periods
        的口径一致，故从第一根日线 Bar 起即为 ready。
        注：状态机纪元从喂入起点起算——"纪元与回测历史是否对齐"属于信号可信度
        问题，由策略侧控制喂入起点（补足预热历史）解决，不在此表达。"""
        return self._ema_state[self.EMA_SPANS[-1]] is not None

    @property
    def breakdown_today(self) -> bool:
        return self.pack_breakdown_today

    @property
    def breakup_today(self) -> bool:
        return self.pack_breakup_today

    def _update_ema(self, span: int, value: float) -> float:
        ema = self._ema_state[span]
        if ema is None:
            ema = value
        else:
            alpha = 2.0 / (span + 1.0)
            ema = (1.0 - alpha) * ema + alpha * value
        self._ema_state[span] = ema
        return ema

    def update_bar(self, bar: BarData):
        close = float(bar.close_price)
        ema5 = self.ema5 = self._update_ema(5, close)
        ema10 = self.ema10 = self._update_ema(10, close)
        ema20 = self.ema20 = self._update_ema(20, close)
        ema40 = self.ema40 = self._update_ema(40, close)
        ema60 = self.ema60 = self._update_ema(60, close)

        pack_all_above = (ema5 > ema40
                          and ema10 > ema40
                          and ema20 > ema40)
        pack_all_below = (ema5 < ema40
                          and ema10 < ema40
                          and ema20 < ema40)
        pack_mixed = (not pack_all_above) and (not pack_all_below)

        self.pack_breakdown_today = False
        self.pack_breakup_today = False

        pack_mixed_gap_ok = (self.max_mixed_gap_days is None
                             or self.pack_mixed_run_days <= self.max_mixed_gap_days)

        if pack_all_below:
            self.pack_breakdown_today = bool(not self.pack_prev_all_below
                                             and pack_mixed_gap_ok
                                             and self.pack_max_above_run_days >= self.min_regime_days)
            self.pack_above_run_days = 0
            self.pack_max_above_run_days = 0
        else:
            self.pack_above_run_days = self.pack_above_run_days + 1 if pack_all_above else 0
            self.pack_max_above_run_days = max(self.pack_max_above_run_days, self.pack_above_run_days)

        if pack_all_above:
            self.pack_breakup_today = bool(not self.pack_prev_all_above
                                           and pack_mixed_gap_ok
                                           and self.pack_max_below_run_days >= self.min_regime_days)
            self.pack_below_run_days = 0
            self.pack_max_below_run_days = 0
        else:
            self.pack_below_run_days = self.pack_below_run_days + 1 if pack_all_below else 0
            self.pack_max_below_run_days = max(self.pack_max_below_run_days, self.pack_below_run_days)

        if pack_mixed:
            self.pack_mixed_run_days += 1
        else:
            self.pack_mixed_run_days = 0

        self.pack_prev_all_above = pack_all_above
        self.pack_prev_all_below = pack_all_below

        # 通道开仓路径的多头/空头排列天数（v33/v41 日线指标口径，非状态机本体）
        ema_long_bull = bool(ema5 > ema10 and ema10 > ema20)
        ema_long_bear = bool(ema5 < ema10 and ema10 < ema20)
        self.ema_long_bull_days = self.ema_long_bull_days + 1 if ema_long_bull else 0
        self.ema_long_bear_days = self.ema_long_bear_days + 1 if ema_long_bear else 0

        # 排列维持门（滚动窗口容忍计数；arr_tol_days=None 时关闭，维持 None）
        if self.arr_tol_days is not None:
            self._arr_bull_hist.append(ema_long_bull)
            self._arr_bear_hist.append(ema_long_bear)
            if len(self._arr_bull_hist) >= self.arr_window_days:
                bull_breaks = sum(1 for x in self._arr_bull_hist if not x)
                bear_breaks = sum(1 for x in self._arr_bear_hist if not x)
                self.bull_arr_window_ok = bool(ema_long_bull and bull_breaks <= self.arr_tol_days)
                self.bear_arr_window_ok = bool(ema_long_bear and bear_breaks <= self.arr_tol_days)

        self.bar_count += 1

    def __str__(self) -> str:
        info = (
            f"[EmaPackCrossStat]: "
            f"ema5: {self.ema5}, "
            f"ema10: {self.ema10}, "
            f"ema20: {self.ema20}, "
            f"ema40: {self.ema40}, "
            f"ema_long_bull_days: {self.ema_long_bull_days}, "
            f"ema_long_bear_days: {self.ema_long_bear_days}, "
            f"pack_above_run_days: {self.pack_above_run_days}, "
            f"pack_below_run_days: {self.pack_below_run_days}, "
            f"pack_max_above_run_days: {self.pack_max_above_run_days}, "
            f"pack_max_below_run_days: {self.pack_max_below_run_days}, "
            f"pack_mixed_run_days: {self.pack_mixed_run_days}, "
            f"min_regime_days: {self.min_regime_days}, "
            f"max_mixed_gap_days: {self.max_mixed_gap_days}, "
            f"bull_arr_window_ok: {self.bull_arr_window_ok}, "
            f"bear_arr_window_ok: {self.bear_arr_window_ok}, "
        )

        return info

class SmaPackCrossStat:
    """均线束三线全穿 SMA40 首次穿越信号机（流式增量版，EmaPackCrossStat 的 SMA 对照版）。

    状态机与 EmaPackCrossStat 逐条同构（pack_all_above/below 判定、run/max 计数、
    min_regime_days 门、max_mixed_gap_days 门、breakup/breakdown 首次穿越标志、
    long_bull/bear 排列天数），仅把 EMA5/10/20/40/60 换成
    SMA5/10/20/40/60（close 的 rolling(span).mean()，逐值等价于研究端 rolling 口径）。

    与 EMA 版的两点结构性差异（对照实验须知）：
    - SMA 为窗口均值，需 span 根日线预热：sma40 自第 40 根日线、sma60 自第 60 根
      日线起有值。预热期内（sma5/10/20/40 未齐）状态机不推进（信号恒 False、
      计数器保持 0）；EMA 版首根 Bar 即以 close 种子产值并推进状态机。
    - EMA 对近期价格权重更高（响应快、贴价）；SMA 为等权（更平滑、滞后更深），
      两者的 pack 归属日与穿越日不保证一致——这正是本对照版的度量对象。
    """

    SMA_SPANS = (5, 10, 20, 40, 60)

    def __init__(self,
                 min_regime_days: int = 30,
                 max_mixed_gap_days: int | None = None):
        self.min_regime_days = min_regime_days
        self.max_mixed_gap_days = max_mixed_gap_days

        self.bar_count = 0

        self.sma5: float | None = None
        self.sma10: float | None = None
        self.sma20: float | None = None
        self.sma40: float | None = None
        self.sma60: float | None = None

        self.pack_above_run_days = 0
        self.pack_below_run_days = 0
        self.pack_max_above_run_days = 0
        self.pack_max_below_run_days = 0
        self.pack_mixed_run_days = 0
        self.pack_prev_all_above = False
        self.pack_prev_all_below = False

        self.pack_breakdown_today = False
        self.pack_breakup_today = False

        self.sma_long_bull_days = 0
        self.sma_long_bear_days = 0

        self._window: dict[int, deque] = {span: deque(maxlen=span) for span in self.SMA_SPANS}

    @property
    def context_ready(self) -> bool:
        """数据可用性标志：SMA5/10/20/40/60 全部可产值（第 60 根日线起）。"""
        return self.sma60 is not None

    @property
    def _machine_ready(self) -> bool:
        """状态机推进门槛：SMA5/10/20/40 可产值（第 40 根日线起）。"""
        return self.sma40 is not None

    @property
    def breakdown_today(self) -> bool:
        return self.pack_breakdown_today

    @property
    def breakup_today(self) -> bool:
        return self.pack_breakup_today

    def _update_sma(self, span: int, value: float) -> float | None:
        window = self._window[span]
        window.append(value)
        if len(window) < span:
            return None
        return sum(window) / span

    def update_bar(self, bar: BarData):
        close = float(bar.close_price)
        sma5 = self.sma5 = self._update_sma(5, close)
        sma10 = self.sma10 = self._update_sma(10, close)
        sma20 = self.sma20 = self._update_sma(20, close)
        sma40 = self.sma40 = self._update_sma(40, close)
        sma60 = self.sma60 = self._update_sma(60, close)
        self.bar_count += 1

        if not self._machine_ready:
            return  # 预热期：状态机不推进（信号恒 False、计数器保持 0）

        pack_all_above = (sma5 > sma40
                          and sma10 > sma40
                          and sma20 > sma40)
        pack_all_below = (sma5 < sma40
                          and sma10 < sma40
                          and sma20 < sma40)
        pack_mixed = (not pack_all_above) and (not pack_all_below)

        self.pack_breakdown_today = False
        self.pack_breakup_today = False

        pack_mixed_gap_ok = (self.max_mixed_gap_days is None
                             or self.pack_mixed_run_days <= self.max_mixed_gap_days)

        if pack_all_below:
            self.pack_breakdown_today = bool(not self.pack_prev_all_below
                                             and pack_mixed_gap_ok
                                             and self.pack_max_above_run_days >= self.min_regime_days)
            self.pack_above_run_days = 0
            self.pack_max_above_run_days = 0
        else:
            self.pack_above_run_days = self.pack_above_run_days + 1 if pack_all_above else 0
            self.pack_max_above_run_days = max(self.pack_max_above_run_days, self.pack_above_run_days)

        if pack_all_above:
            self.pack_breakup_today = bool(not self.pack_prev_all_above
                                           and pack_mixed_gap_ok
                                           and self.pack_max_below_run_days >= self.min_regime_days)
            self.pack_below_run_days = 0
            self.pack_max_below_run_days = 0
        else:
            self.pack_below_run_days = self.pack_below_run_days + 1 if pack_all_below else 0
            self.pack_max_below_run_days = max(self.pack_max_below_run_days, self.pack_below_run_days)

        if pack_mixed:
            self.pack_mixed_run_days += 1
        else:
            self.pack_mixed_run_days = 0

        self.pack_prev_all_above = pack_all_above
        self.pack_prev_all_below = pack_all_below

        # 通道开仓路径的多头/空头排列天数（与 EMA 版的 ema_long_bull/bear_days 同构）
        sma_long_bull = bool(sma5 > sma10 and sma10 > sma20)
        sma_long_bear = bool(sma5 < sma10 and sma10 < sma20)
        self.sma_long_bull_days = self.sma_long_bull_days + 1 if sma_long_bull else 0
        self.sma_long_bear_days = self.sma_long_bear_days + 1 if sma_long_bear else 0

    def __str__(self) -> str:
        info = (
            f"[SmaPackCrossStat]: "
            f"sma5: {self.sma5}, "
            f"sma10: {self.sma10}, "
            f"sma20: {self.sma20}, "
            f"sma40: {self.sma40}, "
            f"sma_long_bull_days: {self.sma_long_bull_days}, "
            f"sma_long_bear_days: {self.sma_long_bear_days}, "
            f"pack_above_run_days: {self.pack_above_run_days}, "
            f"pack_below_run_days: {self.pack_below_run_days}, "
            f"pack_max_above_run_days: {self.pack_max_above_run_days}, "
            f"pack_max_below_run_days: {self.pack_max_below_run_days}, "
            f"pack_mixed_run_days: {self.pack_mixed_run_days}, "
            f"min_regime_days: {self.min_regime_days}, "
            f"max_mixed_gap_days: {self.max_mixed_gap_days}, "
        )

        return info

class AtrStat:
    """TR / ATR 的流式增量版。

    对齐 v33/v41 日线指标：tr = max(H-L, |H-前收|, |L-前收|)（首日无前收为 None）；
    atr = tr 的 ewm(alpha=1/atr_period, adjust=False, min_periods=atr_period)
    （atr_period 同一个数既是 alpha 母数也是 min_periods，研究口径）。
    预热期内 atr 为 None；tr/atr 对应研究版 atr_14（atr 字段）列。
    """

    def __init__(self, atr_period: int = 14):
        self.atr_period = atr_period
        self.bar_count = 0

        self.tr: float | None = None
        self.atr: float | None = None

        self._prev_close: float | None = None
        self._tr_ema: float | None = None
        self._tr_count = 0

    @property
    def context_ready(self) -> bool:
        return self.atr is not None

    def update_bar(self, bar: BarData):
        high = float(bar.high_price)
        low = float(bar.low_price)
        close = float(bar.close_price)

        if self._prev_close is None:
            self.tr = None
        else:
            self.tr = max(high - low,
                          abs(high - self._prev_close),
                          abs(low - self._prev_close))
        self._prev_close = close

        if self.tr is not None:
            if self._tr_ema is None:
                self._tr_ema = self.tr
            else:
                alpha = 1.0 / self.atr_period
                self._tr_ema = (1.0 - alpha) * self._tr_ema + alpha * self.tr
            self._tr_count += 1
            if self._tr_count >= self.atr_period:
                self.atr = self._tr_ema

        self.bar_count += 1

    def __str__(self) -> str:
        info = (
            f"[AtrStat]: "
            f"atr: {self.atr}, "
            f"atr_period: {self.atr_period}"
        )

        return info

class TrueGapStat:
    """日线真实缺口（全天未回补）的流式增量版。

    对齐 v33/v41：
    - is_true_gap_up / is_true_gap_down：low > 昨日 high / high < 昨日 low
      （首日无前值，研究版 NaN 比较为 False，这里保持 bool False，语义一致）
    - true_gap_up_pct / true_gap_down_pct = 缺口点数 / 昨日 close
      （首日无前值为 None，无缺口为 0.0）
    平仓链只使用 pct 列（研究版经 shift(1) 后的 daily_true_gap_*_pct）。
    """

    def __init__(self):
        self.bar_count = 0

        self.is_true_gap_up: bool = False
        self.is_true_gap_down: bool = False
        self.true_gap_up_pct: float | None = None
        self.true_gap_down_pct: float | None = None

        self._prev_close: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None

    @property
    def context_ready(self) -> bool:
        return self.true_gap_up_pct is not None

    def update_bar(self, bar: BarData):
        high = float(bar.high_price)
        low = float(bar.low_price)
        close = float(bar.close_price)

        if self._prev_close is None:
            self.is_true_gap_up = False
            self.is_true_gap_down = False
            self.true_gap_up_pct = None
            self.true_gap_down_pct = None
        else:
            self.is_true_gap_up = bool(low > self._prev_high)
            self.is_true_gap_down = bool(high < self._prev_low)
            self.true_gap_up_pct = (low - self._prev_high) / self._prev_close \
                if self.is_true_gap_up else 0.0
            self.true_gap_down_pct = (self._prev_low - high) / self._prev_close \
                if self.is_true_gap_down else 0.0

        self._prev_close = close
        self._prev_high = high
        self._prev_low = low
        self.bar_count += 1

    def __str__(self) -> str:
        info = (
            f"[TrueGapStat]: "
            f"is_true_gap_up: {self.is_true_gap_up}, "
            f"is_true_gap_down: {self.is_true_gap_down}, "
            f"true_gap_up_pct: {self.true_gap_up_pct}, "
            f"true_gap_down_pct: {self.true_gap_down_pct}"
        )

        return info

class KLineStat:
    """日线 K 线形态 + 巨K判定的流式增量版。

    对齐 v33/v41（平仓链用到的子集）：
    - kline_direction = sign(close - open) ∈ {-1, 0, 1}
    - kline_body_ratio = |close - open| / (high - low)（上下影线比未使用，未实现）
    - kline_range_top_n = 振幅的 rolling(range_lookback).quantile(range_quantile)
    - is_kline_long = (振幅 >= top_n) & (振幅 > 0)
    top_n 未过预热期（默认 60 根）时 is_kline_long 为 None
    （研究版该期为 False，falsy 语义一致）。
    """

    def __init__(self,
                 range_lookback: int = 60,
                 range_quantile: float = 0.9):
        self.range_lookback = range_lookback
        self.range_quantile = range_quantile

        self.bar_count = 0

        self.kline_direction: int = 0
        self.kline_body_ratio: float | None = None
        self.kline_range_top_n: float | None = None
        self.is_kline_long: bool | None = None

        self._range_window: deque[float] = deque(maxlen=range_lookback)

    @property
    def context_ready(self) -> bool:
        return self.is_kline_long is not None

    def update_bar(self, bar: BarData):
        open_price = float(bar.open_price)
        high = float(bar.high_price)
        low = float(bar.low_price)
        close = float(bar.close_price)

        body = close - open_price
        abs_body = abs(body)
        kline_range = high - low

        self.kline_direction = 1 if body > 0 else (-1 if body < 0 else 0)

        # 对齐研究版 abs_body / range（0/0 → NaN，x/0 → inf）
        if kline_range > 0:
            self.kline_body_ratio = abs_body / kline_range
        else:
            self.kline_body_ratio = float('nan') if abs_body == 0 else float('inf')

        self._range_window.append(kline_range)
        if len(self._range_window) == self.range_lookback:
            self.kline_range_top_n = float(
                np.quantile(list(self._range_window),
                            self.range_quantile,
                            method="linear")
            )
            self.is_kline_long = bool(kline_range >= self.kline_range_top_n
                                      and kline_range > 0)
        else:
            self.kline_range_top_n = None
            self.is_kline_long = None

        self.bar_count += 1

    def __str__(self) -> str:
        info = (
            f"[KLineStat]: "
            f"kline_direction: {self.kline_direction}, "
            f"kline_body_ratio: {self.kline_body_ratio}, "
            f"kline_range_top_n: {self.kline_range_top_n}, "
            f"is_kline_long: {self.is_kline_long}, "
            f"range_lookback: {self.range_lookback}, "
            f"range_quantile: {self.range_quantile}"
        )

        return info

class TrixStat:
    """TRIX 及其平仓条件的流式增量版。

    对齐 factor/momentum.py calc_trix 在 v33/v41 的默认口径：
    - 三级 EMA：close 的 ewm(span=trix_period, adjust=False, min_periods=trix_period)，
      alpha = 2/(period+1)；前级未过 min_periods 时对后级按 NaN 跳过（不推进计数）
    - trix = 100 * (ema3 / ema3.shift(1) - 1)
    - trix_signal = trix 的 rolling(trix_signal_period).mean()
    - trix_hist = trix - trix_signal（prev_hist 即研究版 prev_trix_hist，内部维护）
    - trix_allow_close_long = (hist < prev_hist) & (hist < 0)，short 反之
    - trix_pos_days / neg_days = hist 连续为正/负天数（研究版 groupby+cumsum 等价；hist 未就绪计 0）
    hist 未就绪时 allow_close_* 为 None（研究版 False，falsy 语义一致）。
    """

    def __init__(self,
                 trix_period: int = 12,
                 trix_signal_period: int = 9):
        self.trix_period = trix_period
        self.trix_signal_period = trix_signal_period

        self.bar_count = 0

        self.trix: float | None = None
        self.trix_signal: float | None = None
        self.trix_hist: float | None = None
        self.trix_allow_close_long: bool | None = None
        self.trix_allow_close_short: bool | None = None
        self.trix_pos_days = 0
        self.trix_neg_days = 0

        self._ema_values: list[float | None] = [None, None, None]
        self._ema_counts = [0, 0, 0]
        self._signal_window: deque[float] = deque(maxlen=trix_signal_period)
        self._prev_hist: float | None = None
        self._prev_ema3: float | None = None

    @property
    def context_ready(self) -> bool:
        return self.trix_hist is not None

    def update_bar(self, bar: BarData):
        close = float(bar.close_price)
        alpha = 2.0 / (self.trix_period + 1.0)

        cur = close
        for idx in range(3):
            ema = self._ema_values[idx]
            if ema is None:
                self._ema_values[idx] = cur
            else:
                self._ema_values[idx] = (1.0 - alpha) * ema + alpha * cur
            self._ema_counts[idx] += 1
            if self._ema_counts[idx] < self.trix_period:
                break
            cur = self._ema_values[idx]

        if self._ema_counts[2] > self.trix_period:
            self.trix = 100.0 * (self._ema_values[2] / self._prev_ema3 - 1)

            self._signal_window.append(self.trix)
            if len(self._signal_window) == self.trix_signal_period:
                self.trix_signal = sum(self._signal_window) / self.trix_signal_period
                cur_hist = self.trix - self.trix_signal
                first_hist_day = self._prev_hist is None
                if first_hist_day:
                    # 对齐研究版：hist 首个有效日的 prev_hist 为 NaN，比较结果为 False
                    self.trix_allow_close_long = False
                    self.trix_allow_close_short = False
                else:
                    self.trix_allow_close_long = bool(cur_hist < self._prev_hist
                                                      and cur_hist < 0)
                    self.trix_allow_close_short = bool(cur_hist > self._prev_hist
                                                       and cur_hist > 0)
                self.trix_pos_days = self.trix_pos_days + 1 if cur_hist > 0 else 0
                self.trix_neg_days = self.trix_neg_days + 1 if cur_hist < 0 else 0
                self._prev_hist = cur_hist
                self.trix_hist = cur_hist

        self._prev_ema3 = self._ema_values[2]
        self.bar_count += 1

    def __str__(self) -> str:
        info = (
            f"[TrixStat]: "
            f"trix: {self.trix}, "
            f"trix_signal: {self.trix_signal}, "
            f"trix_hist: {self.trix_hist}, "
            f"trix_allow_close_long: {self.trix_allow_close_long}, "
            f"trix_allow_close_short: {self.trix_allow_close_short}, "
            f"trix_pos_days: {self.trix_pos_days}, "
            f"trix_neg_days: {self.trix_neg_days}, "
            f"trix_period: {self.trix_period}, "
            f"trix_signal_period: {self.trix_signal_period}"
        )

        return info

class ExtremeWindowStat:
    """日线极值窗口（60 日最高/最低）的流式增量版。

    对齐 v33/v41/v52 日线指标：
    - extreme_window_high = high 的 rolling(extreme_lookback).max()（含当日）
    - extreme_window_low  = low  的 rolling(extreme_lookback).min()（含当日）
    预热期内为 None（研究版 NaN → strict dropna）。

    执行层映射（与 RangeBreakoutStat 同一约定，类输出未 shift 的信号层值）：
    v41/v52 盘中消费的是 shift(1) 后的"前一交易日口径"（在 T 日盘中判断
    cur_can_open_long:  close < 极值低 * (1 + max_extreme_distance_pct)
    cur_can_open_short: close > 极值高 * (1 - max_extreme_distance_pct)）。
    流式时序：T 日日线收线喂入本类 → T+1 盘中读到的是 T 日收线后的窗口值，
    与研究版 shift(1) 语义一致，调用方无需再 shift。
    """

    def __init__(self, extreme_lookback: int = 60):
        self.extreme_lookback = extreme_lookback
        self.bar_count = 0

        self.extreme_window_high: float | None = None
        self.extreme_window_low: float | None = None

        self._high_window: deque[float] = deque(maxlen=extreme_lookback)
        self._low_window: deque[float] = deque(maxlen=extreme_lookback)

    @property
    def context_ready(self) -> bool:
        return self.extreme_window_high is not None

    def update_bar(self, bar: BarData):
        self._high_window.append(float(bar.high_price))
        self._low_window.append(float(bar.low_price))

        if len(self._high_window) == self.extreme_lookback:
            self.extreme_window_high = max(self._high_window)
            self.extreme_window_low = min(self._low_window)

        self.bar_count += 1

    def __str__(self) -> str:
        info = (
            f"[ExtremeWindowStat]: "
            f"extreme_window_high: {self.extreme_window_high}, "
            f"extreme_window_low: {self.extreme_window_low}, "
            f"extreme_lookback: {self.extreme_lookback}"
        )

        return info

class IntradayStat:
    """执行层日内统计：一个逻辑交易日的分钟 K 线增量统计版。

    生命周期 = 一个逻辑交易日，由策略管理：每个新交易日 new 一个实例，构造时
    注入上一交易日的日 K BarData（重采样口径的合成日 Bar），随后用 update_bar
    逐根喂入当日的分钟 K，直到该交易日结束。实例不持有跨日状态、不知道未来的
    交易日，也不关心时段配置——它只负责"本交易日内"的增量统计。

    统计指标（v41/v52 盘中实际消费的最小集）：
    1. intraday_bar_index           本日内第几根分钟 K（自实例创建起的喂入计数，1 起）
    2. intraday_return_daily_open   当根收盘 / 当日开盘 - 1
                                    （当日开盘 = 首根喂入 Bar 的 open，即日 K
                                    重采样口径的 daily_open）
    3. intraday_open_gap_up_pct /
       intraday_open_gap_down_pct   开盘跳空幅度，相对上一交易日日 K：
                                    up   = (day_open - prev_daily_high) / prev_daily_close
                                    down = (prev_daily_low - day_open) / prev_daily_close
                                    未跳空时为 0.0；首根 Bar 确立开盘后全天恒定。
                                    （研究版另算的 is/point/covered 系列 v41/v52
                                    未消费，不实现）

    首个交易日没有上一交易日：prev_daily_bar=None 时 gap 特征恒 None（falsy，
    与研究版首日行由 strict dropna 丢弃的行为一致）。

    context_ready = 首根 Bar 已喂入（当日开盘确立后三组特征全部可读）——
    只表达数据可用性，不涉及信号状态。
    """

    def __init__(self, prev_daily_bar: BarData | None = None):
        # 上一交易日日 K 基价（重采样口径），跳空特征的比较基准
        self.prev_daily_high = float(prev_daily_bar.high_price) if prev_daily_bar is not None else None
        self.prev_daily_low = float(prev_daily_bar.low_price) if prev_daily_bar is not None else None
        self.prev_daily_close = float(prev_daily_bar.close_price) if prev_daily_bar is not None else None

        self.intraday_bar_index: int = 0

        self.intraday_return_daily_open: float | None = None
        self.intraday_open_gap_up_pct: float | None = None
        self.intraday_open_gap_down_pct: float | None = None

        self._day_open: float | None = None

    @property
    def context_ready(self) -> bool:
        return self._day_open is not None

    def update_bar(self, bar: BarData) -> None:
        self.intraday_bar_index += 1

        if self._day_open is None:
            self._day_open = float(bar.open_price)
            if self.prev_daily_close is not None:
                up_point = self._day_open - self.prev_daily_high
                down_point = self.prev_daily_low - self._day_open
                self.intraday_open_gap_up_pct = float(up_point / self.prev_daily_close) if up_point > 0 else 0.0
                self.intraday_open_gap_down_pct = float(down_point / self.prev_daily_close) if down_point > 0 else 0.0

        self.intraday_return_daily_open = float(bar.close_price) / self._day_open - 1.0

    def __str__(self) -> str:
        info = (
            f"[IntradayStat]: "
            f"intraday_return_daily_open: {self.intraday_return_daily_open}, "
            f"intraday_open_gap_up_pct: {self.intraday_open_gap_up_pct}, "
            f"intraday_open_gap_down_pct: {self.intraday_open_gap_down_pct}, "
            f"prev_daily_high: {self.prev_daily_high}, "
            f"prev_daily_low: {self.prev_daily_low}, "
            f"prev_daily_close: {self.prev_daily_close}, "
        )

        return info

class SarStat:
    def __init__(self,
                 af_start: float = 0.02,
                 af_step: float = 0.02,
                 af_max: float = 0.2):
        self.af_start = af_start
        self.af_step = af_step
        self.af_max = af_max

        self.bar_count: int = 0

        # 对外读取口径（当根收盘后状态）
        self.sar: float | None = None  # 当日 SAR 点位
        self.sar_trend: int | None = None  # +1 上涨 / -1 下跌；首根之前为 None

        # 内部状态（滚动推进）
        self._trend: int = 1
        self._sar: float | None = None
        self._ep: float | None = None
        self._af: float = af_start
        # 保留最近 3 根 high/low，供 candidate 的"前两根"约束回看
        self._highs: deque = deque(maxlen=3)
        self._lows: deque = deque(maxlen=3)

    @property
    def context_ready(self) -> bool:
        return self.sar_trend is not None

    def update_bar(self, bar) -> None:
        """喂入一根合成日线（bar 需要 high_price / low_price 属性）"""
        high = float(bar.high_price)
        low = float(bar.low_price)

        self.bar_count += 1

        if self.bar_count == 1:
            # 初始：假设上涨趋势
            self._trend = 1
            self._sar = low
            self._ep = high
            self._af = self.af_start
        else:
            candidate = self._sar + self._af * (self._ep - self._sar)

            # candidate 极值限制：i=1 取前一根，i>=2 取前两根
            if self.bar_count >= 3:
                if self._trend == 1:
                    candidate = min(candidate, self._lows[-1], self._lows[-2])
                else:
                    candidate = max(candidate, self._highs[-1], self._highs[-2])
            else:
                if self._trend == 1:
                    candidate = min(candidate, self._lows[-1])
                else:
                    candidate = max(candidate, self._highs[-1])

            if self._trend == 1:
                if low < candidate:
                    # 反转为下跌趋势：SAR 跳到前一段极值高点
                    self._trend = -1
                    self._sar = self._ep
                    self._ep = low
                    self._af = self.af_start
                else:
                    self._sar = candidate
                    if high > self._ep:
                        self._ep = high
                        self._af = min(self._af + self.af_step, self.af_max)
            else:
                if high > candidate:
                    # 反转为上涨趋势：SAR 跳到前一段极值低点
                    self._trend = 1
                    self._sar = self._ep
                    self._ep = high
                    self._af = self.af_start
                else:
                    self._sar = candidate
                    if low < self._ep:
                        self._ep = low
                        self._af = min(self._af + self.af_step, self.af_max)

        # 维护"前两根"回看状态（处理完当根后再入队）
        self._highs.append(high)
        self._lows.append(low)

        # 暴露当根口径
        self.sar = self._sar
        self.sar_trend = self._trend

    def __str__(self) -> str:
        return (f"[SarStat]: sar: {self.sar}, sar_trend: {self.sar_trend}, "
                f"af: {self._af}, ep: {self._ep}, bar_count: {self.bar_count}")

class Sar2Stat:
    """同花顺/期货通口径 SAR（SAR2，流式增量版）。

    规格来源：jm2701 日线 26 根实测数据反推、极星内 26/26 逐分验证的
    期货通/同花顺 SAR 递推规则（对照文档：
    /Users/wangdiqi/workspace/quant/epolestar/SAR-THS-实现与验证文档.md；
    极星指标实现：epolestar-sar-ths-final.py）。

    递推规则（step/af_max 对应期货通 STEP=2/MVALUE=20 的百分比口径）：
      首根种子：pos=+1(多)、af_bars=1、runext=H(0)、
                SAR(0) = L(0) + step × (H(0) − L(0))
      第 i 根：af_bars = af_bars(i-1) + 1（每根固定 +1，与创新高/新低无关）
               AF = min(step × af_bars, af_max)
      多头：cand = SAR(i-1) + AF × (H(i-1) − SAR(i-1))   # EP = 上一根最高价
            runext = max(runext(i-1), H(i))
            若 L(i) < cand → 反转：pos=-1、af_bars=0、SAR(i)=runext（结束段最高）、
                              runext = L(i)；否则 SAR(i) = cand
      空头：与上对称（EP = 上一根最低价；H(i) > cand 反转，SAR=结束段最低）。

    与经典 Wilder SAR（SarStat）的三点机制差异（反推结论）：
      1. EP 每根重置为"上一根自身的最高/最低价"——非本段运行极值；
      2. AF 每根固定 +step——仅创新极值时递增的经典口径不同；
      3. 无前两根 clamp、无 SAR 单向不回头修正。
      行为差异：灵敏、反转多、点贴价格（SarStat 抗震荡、点可远离价格）。

    注意：递推指标——首个趋势段的取值依赖喂入起点（历史起点须与信号源一致，
    对应极星"图表需加载与期货通相同历史起点"）；其后每次反转重新锚定，
    喂入起点差异自然收敛。参数 n（期货通 N，校准中作用未定）仅为接口占位。
    """

    def __init__(self,
                 step: float = 0.02,
                 af_max: float = 0.2,
                 n: int = 4):  # noqa: ARG002 - 期货通 N 参数，递推未用到（接口占位）
        self.step = step
        self.af_max = af_max
        self.n = n

        self.bar_count: int = 0

        # 对外读取口径（当根收盘后状态）
        self.sar: float | None = None        # 当日 SAR 点位
        self.sar_trend: int | None = None    # +1 多 / -1 空
        self.af_bars: int | None = None      # 距最近一次反转的根数（反转根记 0）

        # 内部状态（滚动推进）
        self._pos: int = 1
        self._af_bars: int = 1
        self._sar: float | None = None
        self._runext: float | None = None
        self._prev_high: float | None = None   # 上一根最高价（EP 用）
        self._prev_low: float | None = None    # 上一根最低价（EP 用）
        self._seeded: bool = False

    @property
    def context_ready(self) -> bool:
        return self.sar is not None

    def update_bar(self, bar: BarData) -> None:
        """喂入一根合成日线（bar 需要 high_price / low_price 属性）"""
        high = float(bar.high_price)
        low = float(bar.low_price)

        if not self._seeded:
            # 首根种子：pos=+1、af_bars=1、runext=H(0)、SAR = L + step×(H−L)
            self._pos = 1
            self._af_bars = 1
            self._runext = high
            self._sar = low + self.step * (high - low)
            self._seeded = True
        else:
            af_bars = self._af_bars + 1                     # 每根固定 +1（含反转后第一根）
            af = min(self.step * af_bars, self.af_max)

            if self._pos == 1:
                cand = self._sar + af * (self._prev_high - self._sar)   # EP = 上一根最高价
                runext = self._runext if self._runext > high else high
                if low < cand:                              # 击穿 → 转空
                    self._pos = -1
                    af_bars = 0
                    self._sar = runext                      # 结束趋势区间最高
                    self._runext = low                      # 新趋势极值重新累计
                else:
                    self._sar = cand
            else:
                cand = self._sar + af * (self._prev_low - self._sar)    # EP = 上一根最低价
                runext = self._runext if self._runext < low else low
                if high > cand:                             # 突破 → 转多
                    self._pos = 1
                    af_bars = 0
                    self._sar = runext                      # 结束趋势区间最低
                    self._runext = high
                else:
                    self._sar = cand

            self._af_bars = af_bars
            self._runext = runext

        self._prev_high = high
        self._prev_low = low

        # 暴露当根口径
        self.sar = self._sar
        self.sar_trend = self._pos
        self.af_bars = self._af_bars
        self.bar_count += 1

    def __str__(self) -> str:
        return (f"[Sar2Stat]: sar: {self.sar}, sar_trend: {self.sar_trend}, "
                f"af_bars: {self.af_bars}, runext: {self._runext}, bar_count: {self.bar_count}")

class TrendSignStat:
    """滚动窗口收盘涨幅符号（反手顺大势门用，v21 实验 2026-11-27 新增）。

    trend_sign = sign(close / close[-window] − 1)，与 RangeBreakoutStat 的
    channel_cum_ret（close.pct_change(channel_lookback)）同语义、窗口独立参数化。
    预热期（不足 window+1 根日线）为 None（falsy 语义，同库内既有约定）。
    """

    def __init__(self, window: int = 60):
        self.window = window
        self.trend_sign: int | None = None
        self._closes: deque = deque(maxlen=window + 1)

    @property
    def context_ready(self) -> bool:
        return self.trend_sign is not None

    def update_bar(self, bar: BarData) -> None:
        self._closes.append(float(bar.close_price))
        if len(self._closes) > self.window:
            base = self._closes[0]
            if self._closes[-1] > base:
                self.trend_sign = 1
            elif self._closes[-1] < base:
                self.trend_sign = -1
            else:
                self.trend_sign = 0

    def __str__(self) -> str:
        return (f"[TrendSignStat]: window: {self.window}, "
                f"trend_sign: {self.trend_sign}, bar_count: {len(self._closes)}")

class ShortChannelStat:
    """近期 7 日高低点（反转搏击结构破位 & 结构位止损参考，研究版 v81 的
    daily_short_channel_high/low 流式版）。

    与其它 DailyStatManager 系统计一样采用"已完成日线"喂入：
    update_bar 接收上一个（刚结束的）交易日日线，内部按滚动 7 日窗口聚合，
    因此 short_channel_high/low 始终是 T-1 收线后口径（无未来数据）。
    """

    def __init__(self):
        self.short_channel_lookback: int = 7
        self._highs: list[float] = []
        self._lows: list[float] = []

    @property
    def context_ready(self) -> bool:
        return len(self._highs) >= self.short_channel_lookback

    @property
    def short_channel_high(self) -> float:
        return max(self._highs[-self.short_channel_lookback:])

    @property
    def short_channel_low(self) -> float:
        return min(self._lows[-self.short_channel_lookback:])

    def update_bar(self, bar: BarData):
        self._highs.append(bar.high_price)
        self._lows.append(bar.low_price)
        if len(self._highs) > self.short_channel_lookback * 2:
            self._highs = self._highs[-self.short_channel_lookback * 2:]
            self._lows = self._lows[-self.short_channel_lookback * 2:]

    def __str__(self) -> str:
        # 防御：log_indicator 可能在任何日线喂入之前被调用（如回测合并时间轴的
        # 第一根 bar 属夜盘时不产生 completed daily），此时 _highs/_lows 为空，
        # 直接读属性会 max()/min() 空列表崩溃。空态显式显示 None。
        if not self._highs:
            return (f"[ShortChannelStat: ready: {self.context_ready}, "
                    f"short_channel_high: None, "
                    f"short_channel_low: None]")
        return (f"[ShortChannelStat: ready: {self.context_ready}, "
                f"short_channel_high: {self.short_channel_high}, "
                f"short_channel_low: {self.short_channel_low}]")

class VolumeOITrendGateStat:
    """前 N 交易日量仓综合门（研究版 v81 的 _prev_days_gates_pass 流式版）。

    每个"刚结束的"交易日收口一次当日总量（分钟量求和）与该日末根分钟持仓量——
    与研究版逐分钟推进的 deque 完全同构（DailyStatItem.get_bar_data 携带
    daily_volume / daily_open_interest，逐日喂入即等价）。

    条件（v81 语义，全部 T-1 口径、无未来数据；样本不足 fail-open）：
    - 若两 deque 均不足 base_window + 1 个交易日：放行（不启用）；
    - 近 window 日均量 / 近 base 日均量 > vol_ratio_max → 拦截（排除放量破位）；
    - 近 window 日均持仓 / 近 base 日均持仓 > oi_ratio_max → 拦截（排除"缩量+增仓"）；
    - 窗口首/末日总量均为 0 的防御分支直接放行。
    """

    def __init__(self,
                 window: int = 3,
                 base_window: int = 14,
                 vol_ratio_max: float = 1.0,
                 oi_ratio_max: float = 1.0):
        self.window = window
        self.base_window = base_window
        self.vol_ratio_max = vol_ratio_max
        self.oi_ratio_max = oi_ratio_max
        self._volume_deque: list[float] = []
        self._oi_deque: list[float] = []

    @property
    def context_ready(self) -> bool:
        return len(self._volume_deque) >= self.base_window + 1 and len(self._oi_deque) >= self.base_window + 1

    def update_bar(self, bar: BarData):
        """喂入刚完成交易日的日线（含当日总量与日终持仓）"""
        self._volume_deque.append(bar.volume)
        self._oi_deque.append(bar.open_interest)
        if len(self._volume_deque) > self.base_window + 3:
            self._volume_deque = self._volume_deque[-(self.base_window + 3):]
            self._oi_deque = self._oi_deque[-(self.base_window + 3):]

    def gates_pass(self) -> bool:
        if not self.context_ready:
            return True  # 基线样本不足时不启用（fail-open，与研究版一致）
        win = self.window
        vol_dq = self._volume_deque
        oi_dq = self._oi_deque
        if vol_dq[-win] == vol_dq[-1] == 0:
            return True
        vol_recent = sum(vol_dq[-win:]) / win
        vol_base = sum(vol_dq[-self.base_window:]) / self.base_window
        oi_recent = sum(oi_dq[-win:]) / win
        oi_base = sum(oi_dq[-self.base_window:]) / self.base_window
        if vol_base > 0 and vol_recent / vol_base > self.vol_ratio_max:
            return False
        if oi_base > 0 and oi_recent / oi_base > self.oi_ratio_max:
            return False
        return True

    def __str__(self) -> str:
        return (f"[VolumeOITrendGateStat: ready: {self.context_ready}, "
                f"days: {len(self._volume_deque)}, "
                f"gates_pass: {self.gates_pass()}]")


class CclStat:
    """CCL（仓差方向四象限）的流式增量版。

    对齐研究版 calc_ccl（factor/volume_price.py）的日级信号层列：
    - ccl      = 当日持仓量 - 前一日持仓量（研究版 open_interest.diff()）
    - price_change = 当日收盘 - 前一日收盘
    - ccl_type = 价向 × 仓向四象限：
        价格涨+增仓 -> LONG_OPEN / 价格跌+增仓 -> SHORT_OPEN
        价格涨+减仓 -> SHORT_CLOSE / 价格跌+减仓 -> LONG_CLOSE / 其余 FLAT

    首日无前值：ccl/ccl_type 为 None（对应研究版 diff() 的 NaN）。
    仅供绘图与历史消费（v81 起交易条件不再消费 ccl）。
    """

    def __init__(self):
        self.prev_close: float | None = None
        self.prev_open_interest: float | None = None
        self.ccl: float | None = None
        self.ccl_type: str | None = None

    @property
    def context_ready(self) -> bool:
        return self.ccl is not None

    def update_bar(self, bar: BarData) -> None:
        close = float(bar.close_price)
        oi = float(bar.open_interest)

        if self.prev_open_interest is not None and self.prev_close is not None:
            self.ccl = oi - self.prev_open_interest
            price_change = close - self.prev_close
            if price_change > 0 and self.ccl > 0:
                self.ccl_type = "LONG_OPEN"
            elif price_change < 0 and self.ccl > 0:
                self.ccl_type = "SHORT_OPEN"
            elif price_change > 0 and self.ccl < 0:
                self.ccl_type = "SHORT_CLOSE"
            elif price_change < 0 and self.ccl < 0:
                self.ccl_type = "LONG_CLOSE"
            else:
                self.ccl_type = "FLAT"

        self.prev_close = close
        self.prev_open_interest = oi

    def __str__(self) -> str:
        return f"[CclStat]: ccl: {self.ccl}, ccl_type: {self.ccl_type}"

class TrendBreakConfirmStat:
    """趋势破坏-确认引擎（流式版，2026-11-27 预检定标；v30 实验组件）。

    事件级依据（tb_confirm_precheck.py，11 品种日线，fwd20 收盘快照口径）：
    B-死门变体 CERT 33 笔 +3.15%（胜率 45%）/ OOS 25 笔 +0.72%（胜率 52%）——
    家族首个通过双组纪律的反转侧设计。参数经敏感性扫描：净幅（pct 6~10% / atr 2.5~4.0）
    × 占比 0.55~0.60 全平台双组为正（平台非孤峰）；占比 0.65 四格 OOS 全翻负，弃用。

    状态机（第 i 根日线喂入时推进；评估第 i 根只读前 i-1 根的 SAR / 7 日通道 / ATR
    状态 = T-1 语义——内部自持 AtrStat / SarStat / ShortChannelStat 副本，
    先评估后推进，与预检脚本的 snap(i-1) 逐条同构）：

      前提层（armed）：30 日收盘净幅 / ATR14(前日) ≥ net_atr_mult(3.0)
                       ∧ 顺向天数占比 ≥ ratio_th(0.55)，
                       近 30 日内任一日成立即有效（滚动 OR 冻结，防前提自灭）
      破坏标记：armed=d → SAR(前日) 已翻至 -d ∧ 本根收盘破 7 日结构位(前日)
      确认（对外信号）：标记后 20 根内收盘破破坏根极值（延续）
                       ∧ 60 日动量(前一日收盘口径)已翻向新方向（死门）
                       → short_entry_today / long_entry_today = True，
                         entry_stop = 破坏日对侧极值 ∓ 0.5×ATR(前日)
      重置：收盘回吃破坏根对侧极值 / 20 根超时
      冷却：确认入场后 20 根内不再 armed

    交易语义（T 日盘中读 T-1 日收线推进的 flags，与 v41 口径一致）：
    确认发生在第 i 根日线（收盘破位），T=i+1 日盘中可读 → 次日执行，
    引擎成交价与预检假设（确认根收盘）存在一根偏移，引擎级验证裁决。
    """

    def __init__(self,
                 net_atr_mult: float = 3.0,
                 ratio_th: float = 0.55,
                 window: int = 30,
                 freeze: int = 30,
                 confirm_timeout: int = 20,
                 cooldown: int = 20,
                 stop_atr_buffer: float = 0.5,
                 momentum_window: int = 60):
        self.net_atr_mult = net_atr_mult
        self.ratio_th = ratio_th
        self.window = window
        self.freeze = freeze
        self.confirm_timeout = confirm_timeout
        self.cooldown = cooldown
        self.stop_atr_buffer = stop_atr_buffer
        self.momentum_window = momentum_window

        self._sar = SarStat()
        self._ch7 = ShortChannelStat()
        self._atr = AtrStat(14)
        self._closes: deque = deque(maxlen=momentum_window + 1)
        self._armed_flags: deque = deque(maxlen=freeze)

        self.long_entry_today: bool = False
        self.short_entry_today: bool = False
        self.entry_stop: float | None = None

        self._mark: dict | None = None
        self._cooldown = 0
        self.bar_count = 0

    @property
    def context_ready(self) -> bool:
        return (len(self._closes) >= self.momentum_window + 1
                and self._sar.sar_trend is not None
                and self._ch7.context_ready
                and self._atr.atr is not None)

    def update_bar(self, bar: BarData) -> None:
        close = float(bar.close_price)
        self.long_entry_today = False
        self.short_entry_today = False

        # ---- T-1 快照（内部统计此刻状态 = 前日收盘后）----
        sar_t = self._sar.sar_trend
        ch7_lo = self._ch7.short_channel_low if self._ch7.context_ready else None
        ch7_hi = self._ch7.short_channel_high if self._ch7.context_ready else None
        atr = self._atr.atr

        # ---- 前提层（T-1 收盘口径：30 日净幅/ATR + 顺向占比）----
        pd_ = 0
        if len(self._closes) >= self.window + 1 and atr and atr > 0:
            buf = list(self._closes)
            seg = buf[-(self.window + 1):]
            net = (seg[-1] - seg[0]) / atr
            ratio = float(np.mean([seg[k + 1] > seg[k] for k in range(len(seg) - 1)]))
            if net >= self.net_atr_mult and ratio >= self.ratio_th:
                pd_ = 1
            elif net <= -self.net_atr_mult and (1 - ratio) >= self.ratio_th:
                pd_ = -1
        self._armed_flags.append(pd_)
        armed = 1 if 1 in self._armed_flags else (-1 if -1 in self._armed_flags else 0)

        # ---- 状态机（与预检 run_variant2 的 B-死门逐条同构）----
        skip_destruction = False
        if self._cooldown > 0 and self._mark is None:
            self._cooldown -= 1
            skip_destruction = True
        elif self._mark is not None:
            self._mark["age"] += 1
            d_new = -self._mark["dir_orig"]
            if self._mark["age"] > self.confirm_timeout:
                self._mark = None                      # 超时重置
            elif d_new == -1 and close > self._mark["hi"]:
                self._mark = None                      # 回吃重置
            elif d_new == +1 and close < self._mark["lo"]:
                self._mark = None
            else:
                m60_ok = False
                if len(self._closes) >= self.momentum_window + 1:
                    m60 = self._closes[-1] / self._closes[0] - 1  # 60 根动量：close[i-61] → close[i-1]
                    m60_ok = (m60 > 0 and d_new == 1) or (m60 < 0 and d_new == -1)
                if m60_ok and d_new == -1 and close < self._mark["lo"]:
                    self.short_entry_today = True
                    self.entry_stop = self._mark["hi"] + self.stop_atr_buffer * atr
                    self._mark, self._cooldown = None, self.cooldown
                elif m60_ok and d_new == +1 and close > self._mark["hi"]:
                    self.long_entry_today = True
                    self.entry_stop = self._mark["lo"] - self.stop_atr_buffer * atr
                    self._mark, self._cooldown = None, self.cooldown
                elif self._mark is not None:
                    skip_destruction = True            # 标记挂起期间不找新破坏
        if (not skip_destruction and self._mark is None and self._cooldown <= 0 and armed != 0
                and sar_t is not None and ch7_lo is not None):
            d_orig = armed
            if (d_orig == 1 and sar_t == -1 and close < ch7_lo) or \
               (d_orig == -1 and sar_t == 1 and close > ch7_hi):
                self._mark = {"dir_orig": d_orig,
                              "hi": float(bar.high_price), "lo": float(bar.low_price), "age": 0}

        # ---- 内部统计推进（在本根评估之后，供下一根的 T-1 快照）----
        self._sar.update_bar(bar)
        self._ch7.update_bar(bar)
        self._atr.update_bar(bar)
        self._closes.append(close)
        self.bar_count += 1

    def __str__(self) -> str:
        return (f"[TrendBreakConfirmStat]: long_entry: {self.long_entry_today}, "
                f"short_entry: {self.short_entry_today}, entry_stop: {self.entry_stop}, "
                f"mark: {self._mark}, cooldown: {self._cooldown}, bar_count: {self.bar_count}")

class TrendReversalFlagStat:
    """四旗制反转入场引擎（流式版，2026-11-27 预检定标；v31/v32 实验组件）。

    事件级依据（reversal_v2_precheck.py，反弹分母统一 T-1 ATR 后，fwd20 快照口径）：
    v31 格（放量1.2/单日减仓2%/N=3.5）：CERT 35 笔 +1.40%（57%）/ OOS 30 笔 +0.97%（53%）
    v32 格（放量1.2/3日累计4%/N=3.5）：CERT 32 笔 +0.80%（53%）/ OOS 28 笔 +0.94%（50%）
    （缩量侧经口径统一后走弱弃用；N=1.5/2.5 全弱，3.5 为分水岭。）

    结构（第 i 根日线喂入时推进；窗口统计全部 T-1——先评估后推进）：
      前提层（armed）：30 日收盘净幅/ATR14(前日) ≥ net_atr_mult(3.0)
                       ∧ 顺向天数占比 ≥ ratio_th(0.55)，冻结 30 日
      四旗（各 valid_days=5 滚动 OR）：
        C1 量比旗：近3日均量/近14日均量（vol_mode=ge 放量≥th / le 缩量≤th）
        C2 大减仓旗：大规模减仓日（oi_mode=abs2 单日≥2% / cum4 3日累计≥4%；
                    价格方向不关心——用户定稿）
        C3 反弹旗：收盘距 14 日极值(前日) ≥ rebound_atr(3.5)×ATR14(前日)
        C4 SAR旗：SAR(前日) 已翻向被监视趋势的反方向
      入场信号：armed ∧ 四旗齐活 ∧ 翻真边沿（昨日未齐今日齐）∧ 非冷却
                → short/long_entry_today，
                  entry_stop = 14 日极值(前日) ∓ 0.5×ATR(前日)（反转起点失效位）
      冷却：入场后 20 根（边沿期间压制再入场，旗子继续滚动）
    """

    def __init__(self,
                 net_atr_mult: float = 3.0,
                 ratio_th: float = 0.55,
                 window: int = 30,
                 freeze: int = 30,
                 vol_th: float = 1.2,
                 vol_mode: str = "ge",
                 oi_mode: str = "abs2",
                 rebound_atr: float = 3.5,
                 valid_days: int = 5,
                 cooldown: int = 20,
                 stop_atr_buffer: float = 0.5,
                 required_flags: tuple = ("C1", "C2", "C3", "C4"),
                 acc_th: float = 0.03):
        """required_flags（2026-11-29 新增，四旗必要性实验）：齐活判定所需旗集合，
        默认全四旗=历史行为逐字节不变；如 ("C2","C3","C4") = 去量比旗（留一剔除预检：
        去掉后信号+40%、胜率+11pp——量比旗为边缘处负资产）。"""
        self.net_atr_mult = net_atr_mult
        self.ratio_th = ratio_th
        self.window = window
        self.freeze = freeze
        self.vol_th = vol_th
        self.vol_mode = vol_mode
        self.oi_mode = oi_mode
        self.rebound_atr = rebound_atr
        self.valid_days = valid_days
        self.cooldown = cooldown
        self.stop_atr_buffer = stop_atr_buffer
        self._required = tuple(required_flags)
        self.acc_th = acc_th  # oi_mode="acc5" 的 5 日累计增仓阈值（2026-11-29 新增：
        # 特征考古 oi5 |d|=0.73 的兑现——真反转=5日增仓+5.7%（新钱对抗旧趋势），
        # 单日减仓脉冲反相关（获利了结）；acc5 是 C2 的方向修正替换）

        self._sar = SarStat()
        self._atr = AtrStat(14)
        self._closes: deque = deque(maxlen=window + 1)
        self._armed_flags: deque = deque(maxlen=freeze)
        self._vols: deque = deque(maxlen=14)
        self._ois: deque = deque(maxlen=5)
        self._lows: deque = deque(maxlen=14)
        self._highs: deque = deque(maxlen=14)
        self._f1: deque = deque(maxlen=valid_days)
        self._f2: deque = deque(maxlen=valid_days)
        self._f3: deque = deque(maxlen=valid_days)
        self._f4: deque = deque(maxlen=valid_days)
        self._flag_deques = {"C1": self._f1, "C2": self._f2, "C3": self._f3, "C4": self._f4}

        self.long_entry_today: bool = False
        self.short_entry_today: bool = False
        self.entry_stop: float | None = None
        self.struct_low: float | None = None    # 信号日 14 日低点（通道式止损的结构锚）
        self.struct_high: float | None = None   # 信号日 14 日高点
        self._cooldown = 0
        self._prev_allf = False
        self.bar_count = 0

    @property
    def context_ready(self) -> bool:
        return (len(self._closes) >= self.window + 1
                and len(self._vols) >= 14
                and len(self._lows) >= 14
                and len(self._ois) >= 4
                and self._sar.sar_trend is not None
                and self._atr.atr is not None)

    def update_bar(self, bar: BarData) -> None:
        close = float(bar.close_price)
        high = float(bar.high_price)
        low = float(bar.low_price)
        vol = float(bar.volume)
        oi = float(bar.open_interest)
        self.long_entry_today = False
        self.short_entry_today = False

        # ---- T-1 快照 ----
        sar_t = self._sar.sar_trend
        atr = self._atr.atr

        # ---- 前提层（T-1 收盘口径，与 TrendBreakConfirmStat 逐行同构）----
        pd_ = 0
        if len(self._closes) >= self.window + 1 and atr and atr > 0:
            buf = list(self._closes)
            seg = buf[-(self.window + 1):]
            net = (seg[-1] - seg[0]) / atr
            ratio = float(np.mean([seg[k + 1] > seg[k] for k in range(len(seg) - 1)]))
            if net >= self.net_atr_mult and ratio >= self.ratio_th:
                pd_ = 1
            elif net <= -self.net_atr_mult and (1 - ratio) >= self.ratio_th:
                pd_ = -1
        self._armed_flags.append(pd_)
        armed = 1 if 1 in self._armed_flags else (-1 if -1 in self._armed_flags else 0)

        # ---- C1 量比（T-1 量窗口 + 阈值方向）----
        c1 = False
        if len(self._vols) >= 14:
            base = sum(self._vols) / 14
            rec = (self._vols[-1] + self._vols[-2] + self._vols[-3]) / 3
            if base > 0:
                r = rec / base
                c1 = (r >= self.vol_th) if self.vol_mode == "ge" else (r <= self.vol_th)

        # ---- C2 大减仓日（当日 OI 参与，T-1 基准）----
        c2 = False
        if self.oi_mode == "abs2":
            if len(self._ois) >= 1 and self._ois[-1] > 0:
                c2 = (self._ois[-1] - oi) / self._ois[-1] >= 0.02
        elif self.oi_mode == "cum4":
            if len(self._ois) >= 4 and self._ois[-4] > 0:
                c2 = (self._ois[-4] - oi) / self._ois[-4] >= 0.04
        elif self.oi_mode == "acc5":
            # 5 日累计增仓 ≥ acc_th（方向修正旗：新钱进场对抗旧趋势；考古 oi5 |d|=0.73）
            if len(self._ois) >= 5 and self._ois[0] > 0:
                c2 = (oi - self._ois[0]) / self._ois[0] >= self.acc_th

        # ---- C3 反弹幅度（当日 close + T-1 窗口与 ATR）----
        r_long = r_short = None
        if len(self._lows) >= 14 and atr and atr > 0:
            r_long = (close - min(self._lows)) / atr
            r_short = (max(self._highs) - close) / atr

        # ---- 方向化 + 四旗入列 ----
        if armed == 1:      # 多头长趋势 → 监视向下反转（做空）
            f3 = r_short is not None and r_short >= self.rebound_atr
            f4 = sar_t == -1
        elif armed == -1:   # 空头长趋势 → 监视向上反转（做多）
            f3 = r_long is not None and r_long >= self.rebound_atr
            f4 = sar_t == 1
        else:
            f3 = f4 = False
        self._f1.append(c1)
        self._f2.append(c2)
        self._f3.append(f3)
        self._f4.append(f4)
        allf = all(any(self._flag_deques[k]) for k in self._required)

        # ---- 翻真边沿 → 入场信号 ----
        if armed != 0:
            if allf and not self._prev_allf and self._cooldown == 0:
                d_new = -armed
                if d_new == -1:
                    self.short_entry_today = True
                    self.entry_stop = max(self._highs) + self.stop_atr_buffer * atr
                    self.struct_high = max(self._highs)
                else:
                    self.long_entry_today = True
                    self.entry_stop = min(self._lows) - self.stop_atr_buffer * atr
                    self.struct_low = min(self._lows)
                self._cooldown = self.cooldown
            if self._cooldown > 0:
                self._cooldown -= 1          # armed=0 时冻结（与预检逐条一致）
        self._prev_allf = allf

        # ---- 内部统计推进（评估之后）----
        self._sar.update_bar(bar)
        self._atr.update_bar(bar)
        self._closes.append(close)
        self._vols.append(vol)
        self._ois.append(oi)
        self._lows.append(low)
        self._highs.append(high)
        self.bar_count += 1

    def __str__(self) -> str:
        return (f"[TrendReversalFlagStat]: long_entry: {self.long_entry_today}, "
                f"short_entry: {self.short_entry_today}, entry_stop: {self.entry_stop}, "
                f"cooldown: {self._cooldown}, bar_count: {self.bar_count}")

class FastReversalStat:
    """快反转入场引擎（流式版，2026-11-28；v38 实验组件）。

    设计依据（reversal_feature_study.py 特征考古，CERT 61 段 / OOS 59 段参照）：
    armed 段中 79% 最终发生 ≥4×ATR 真反转；真反转 vs 假回调的最强区分特征是
    "拐点可检测点（逆势 1×ATR）处 SAR 尚未反向"（快=暴烈=真；效应量 1.04，OOS 参照 1.33）
    与 5 日累计减仓（真 -5.7% vs 假 +2.2%，离场潮；效应量 0.73——单日大减仓脉冲反而反向，
    获利了结 ≠ 离场潮，故本类用"持续减仓"而非单日事件）。

    状态机（第 i 根日线喂入时推进；窗口统计 T-1——先评估后推进）：
      armed=d：前提层（30 日收盘净幅/ATR14(前日) ≥ 3.0 ∧ 顺向占比 ≥ 0.55，冻结 30）
      趋势极值：armed 期间的运行极值（d=1 取运行最高价 / d=-1 取运行最低价，
               含当根——与考古的 move(k) 定义一致）
      快速破坏：(极值 − close)/ATR14(前日) ≥ fast_atr_mult(1.0)   [方向按 d]
      SAR 未反向：sar_trend(前日) == d（尚无叛徒——暴烈快行情的签名）
      OI 持续减仓：近 5 日中减仓天数 ≥ 4 ∧ 5 日累计减仓 ≥ 3%（方向无关）
      信号 = 上述全真 ∧ 翻真边沿（昨日未全真今日全真）∧ 非冷却
             → short/long_entry_today（方向 = -d），
               trend_extreme = 运行极值（供策略侧通道式止损：
               空 min(极值, close+2×ATR) / 多 max(极值, close-2×ATR)）
      冷却 5 根（用户指示 5/10/14 待扫，先取 5）
    """

    def __init__(self,
                 net_atr_mult: float = 3.0,
                 ratio_th: float = 0.55,
                 window: int = 30,
                 freeze: int = 30,
                 fast_atr_mult: float = 1.0,
                 oi_days_th: int = 4,
                 oi_cum_th: float = 0.03,
                 oi_window: int = 5,
                 cooldown: int = 5):
        self.net_atr_mult = net_atr_mult
        self.ratio_th = ratio_th
        self.window = window
        self.freeze = freeze
        self.fast_atr_mult = fast_atr_mult
        self.oi_days_th = oi_days_th
        self.oi_cum_th = oi_cum_th
        self.oi_window = oi_window
        self.cooldown = cooldown

        self._sar = SarStat()
        self._atr = AtrStat(14)
        self._closes: deque = deque(maxlen=window + 1)
        self._armed_flags: deque = deque(maxlen=freeze)
        self._ois: deque = deque(maxlen=oi_window + 1)

        self.long_entry_today: bool = False
        self.short_entry_today: bool = False
        self.trend_extreme: float | None = None
        self._extreme: float | None = None
        self._prev_armed: int = 0
        self._cooldown = 0
        self._prev_all = False
        self.bar_count = 0

    @property
    def context_ready(self) -> bool:
        return (len(self._closes) >= self.window + 1
                and len(self._ois) >= self.oi_window + 1
                and self._sar.sar_trend is not None
                and self._atr.atr is not None)

    def update_bar(self, bar: BarData) -> None:
        close = float(bar.close_price)
        high = float(bar.high_price)
        low = float(bar.low_price)
        vol = float(bar.volume)
        oi = float(bar.open_interest)
        self.long_entry_today = False
        self.short_entry_today = False

        # ---- T-1 快照 ----
        sar_t = self._sar.sar_trend
        atr = self._atr.atr

        # ---- 前提层（armed，与 TrendBreakConfirmStat 逐行同构）----
        pd_ = 0
        if len(self._closes) >= self.window + 1 and atr and atr > 0:
            buf = list(self._closes)
            seg = buf[-(self.window + 1):]
            net = (seg[-1] - seg[0]) / atr
            ratio = float(np.mean([seg[k + 1] > seg[k] for k in range(len(seg) - 1)]))
            if net >= self.net_atr_mult and ratio >= self.ratio_th:
                pd_ = 1
            elif net <= -self.net_atr_mult and (1 - ratio) >= self.ratio_th:
                pd_ = -1
        self._armed_flags.append(pd_)
        armed = 1 if 1 in self._armed_flags else (-1 if -1 in self._armed_flags else 0)

        # ---- 运行极值跟踪（armed 换向/归零即重置；含当根，与考古 move 定义一致）----
        if armed != self._prev_armed:
            self._extreme = high if armed == 1 else (low if armed == -1 else None)
        elif armed == 1:
            self._extreme = max(self._extreme, high)
        elif armed == -1:
            self._extreme = min(self._extreme, low)
        self._prev_armed = armed

        # ---- 四条信号条件 ----
        fast = False
        if armed != 0 and self._extreme is not None and atr and atr > 0:
            fast = ((self._extreme - close) / atr >= self.fast_atr_mult) if armed == 1 \
                else ((close - self._extreme) / atr >= self.fast_atr_mult)
        sar_alive = (armed == 1 and sar_t == 1) or (armed == -1 and sar_t == -1)
        oi_ok = False
        if len(self._ois) >= self.oi_window + 1 and self._ois[0] > 0:
            ois = list(self._ois)
            drops = sum(ois[k + 1] < ois[k] for k in range(len(ois) - 1)) + (1 if oi < ois[-1] else 0)
            cum = (ois[0] - oi) / ois[0]
            oi_ok = drops >= self.oi_days_th and cum >= self.oi_cum_th

        # ---- 翻真边沿 → 信号 ----
        allc = armed != 0 and fast and sar_alive and oi_ok
        if allc and not self._prev_all and self._cooldown == 0:
            d_new = -armed
            if d_new == -1:
                self.short_entry_today = True
            else:
                self.long_entry_today = True
            self.trend_extreme = self._extreme
            self._cooldown = self.cooldown
        self._prev_all = allc
        if self._cooldown > 0:
            self._cooldown -= 1

        # ---- 内部统计推进（评估之后）----
        self._sar.update_bar(bar)
        self._atr.update_bar(bar)
        self._closes.append(close)
        self._ois.append(oi)
        self.bar_count += 1

    def __str__(self) -> str:
        return (f"[FastReversalStat]: long_entry: {self.long_entry_today}, "
                f"short_entry: {self.short_entry_today}, trend_extreme: {self.trend_extreme}, "
                f"cooldown: {self._cooldown}, bar_count: {self.bar_count}")
