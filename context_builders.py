"""
Context Builders — 将 Python Skill 的原始数据格式化为 LLM 可读的结构化文本。

每个 builder 函数:
1. 调用领域内所有 Python skill 获取 SkillResult（含 .data 原始指标）
2. 格式化为结构化文本，供 LLM Role Card 消费
3. 返回 (context_text, skill_results) — skill_results 供 Agent 组装 AgentResult 使用

注意: context 中不包含 Python 打分，LLM 独立判断。
"""

from data_adapter import DataAdapter
from data_types import SkillResult
from skills.price import (
    calc_price_percentile, calc_ma_structure, calc_momentum,
    calc_volatility, detect_candlestick_patterns, calc_support_resistance,
)
from skills.macro import get_real_rates, get_dollar_signal, get_fed_policy, get_risk_sentiment
from skills.flow import (
    get_cot_analysis, get_etf_flows, get_sge_premium,
    get_gdx_strength, get_central_bank,
)
from skills.season import get_seasonality, get_event_stats


def build_technical_context(adapter: DataAdapter) -> tuple[str, list[SkillResult]]:
    """构建技术分析上下文。包含6个Skill的原始指标数据。"""
    skills = [
        calc_price_percentile(adapter),
        calc_ma_structure(adapter),
        calc_momentum(adapter),
        calc_volatility(adapter),
        detect_candlestick_patterns(adapter),
        calc_support_resistance(adapter),
    ]
    results = {sr.skill_id: sr for sr in skills}

    lines = ["## 当前市场数据", ""]

    # ── 价格分位 ──
    pp = results.get("price_percentile")
    if pp and pp.available:
        d = pp.data
        lines.append("### 价格历史分位")
        lines.append(f"- 当前价格: {d.get('current_price', 'N/A')}")
        lines.append(f"- 近1年分位: {d.get('percentile_1y', 'N/A')}%")
        lines.append(f"- 近3年分位: {d.get('percentile_3y', 'N/A')}%")
        lines.append(f"- 近5年分位: {d.get('percentile_5y', 'N/A')}%")
        lines.append(f"- 同分位历史上1月后涨跌幅: {d.get('fwd_return_1m', 0):+.1f}%")
        lines.append(f"- 同分位历史上3月后涨跌幅: {d.get('fwd_return_3m', 0):+.1f}%")
        lines.append("")

    # ── 均线结构 ──
    ma = results.get("ma_structure")
    if ma and ma.available:
        d = ma.data
        lines.append("### 均线结构")
        lines.append(f"- EMA5: {d.get('ema5', 'N/A')}")
        lines.append(f"- EMA20: {d.get('ema20', 'N/A')}")
        lines.append(f"- EMA60: {d.get('ema60', 'N/A')}")
        lines.append(f"- EMA120: {d.get('ema120', 'N/A')}")
        if d.get('ema250'):
            lines.append(f"- EMA250: {d.get('ema250')}")
        lines.append(f"- 多头排列比例: {d.get('bullish_pairs', 0)}/{d.get('total_pairs', 0)}")
        if d.get('golden_cross'):
            lines.append(f"- EMA20/60金叉，形成{d.get('days_since_cross')}日")
        if d.get('death_cross'):
            lines.append(f"- EMA20/60死叉，形成{d.get('days_since_cross')}日")
        lines.append("")

    # ── 动量指标 ──
    mom = results.get("momentum")
    if mom and mom.available:
        d = mom.data
        lines.append("### 动量指标")
        lines.append(f"- RSI(14): {d.get('rsi_14', 'N/A')} ({d.get('rsi_signal', '')})")
        lines.append(f"- MACD柱: {d.get('macd_hist', 0):.4f}, {'扩张' if d.get('hist_expanding') else '收缩'}")
        if d.get('macd_cross') and d['macd_cross'] != '无':
            lines.append(f"- MACD交叉: {d['macd_cross']}")
        lines.append(f"- 布林带%B: {d.get('bb_percent_b', 0.5):.3f} ({d.get('bb_signal', '')})")
        lines.append("")

    # ── 波动率 ──
    vol = results.get("volatility")
    if vol and vol.available:
        d = vol.data
        lines.append("### 波动率状态")
        lines.append(f"- ATR(14): {d.get('atr_14', 'N/A')} (占价格{d.get('atr_pct', 0):.2f}%)")
        lines.append(f"- 20日年化波动率: {d.get('hist_vol_20d', 0)*100:.1f}%")
        lines.append(f"- 波动率1年分位: {d.get('vol_percentile_1y', 'N/A')}%")
        lines.append(f"- 波动率区间: {d.get('vol_regime', 'N/A')}")
        lines.append(f"- 波动率趋势: {d.get('vol_trend', 'N/A')}")
        lines.append(f"- 建议DCA倍数: {d.get('dca_multiplier', 1.0)}x")
        lines.append("")

    # ── K线形态 ──
    cs = results.get("candlestick")
    if cs and cs.available:
        d = cs.data
        lines.append("### K线形态（近10日）")
        labels = d.get("pattern_labels", [])
        if labels:
            for label in labels:
                lines.append(f"- {label}")
        else:
            lines.append("- 未检测到明显形态")
        lines.append(f"- 多头形态数: {d.get('bull_count', 0)}, 空头形态数: {d.get('bear_count', 0)}")
        lines.append("")

    # ── 支撑压力 ──
    sr = results.get("support_resistance")
    if sr and sr.available:
        d = sr.data
        lines.append("### 关键位置")
        lines.append(f"- 最近压力位: {d.get('nearest_resistance', 'N/A')} (距当前+{d.get('dist_to_resistance_pct', 0):.2f}%)")
        lines.append(f"- 最近支撑位: {d.get('nearest_support', 'N/A')} (距当前{d.get('dist_to_support_pct', 0):.2f}%)")
        lines.append(f"- 区域判断: {d.get('zone_description', 'N/A')}")
        if d.get('resistance_levels'):
            lines.append(f"- 上方压力位: {', '.join(str(x) for x in d['resistance_levels'])}")
        if d.get('support_levels'):
            lines.append(f"- 下方支撑位: {', '.join(str(x) for x in d['support_levels'])}")
        lines.append("")

    return "\n".join(lines), skills


def build_macro_context(adapter: DataAdapter) -> tuple[str, list[SkillResult]]:
    """构建宏观因子上下文。包含4个Skill的原始指标数据。"""
    skills = [
        get_real_rates(adapter),
        get_dollar_signal(adapter),
        get_fed_policy(adapter),
        get_risk_sentiment(adapter),
    ]
    results = {sr.skill_id: sr for sr in skills}

    lines = ["## 宏观因子数据", ""]

    # ── 实际利率 ──
    rr = results.get("real_rates")
    if rr and rr.available:
        d = rr.data
        lines.append("### 实际利率（核心因子，权重最高）")
        lines.append(f"- 10年TIPS收益率: {d.get('real_rate_10y', 'N/A')}%")
        lines.append(f"- 近1月变化: {d.get('real_rate_1m_change_bp', 0):+.0f}bp")
        lines.append(f"- 趋势: {d.get('trend', 'N/A')}")
        lines.append(f"- 5年盈亏平衡通胀率: {d.get('breakeven_5y', 'N/A')}%")
        lines.append(f"- 通胀预期近1月变化: {d.get('breakeven_1m_change_bp', 0):+.0f}bp")
        lines.append("")

    # ── 美元指数 ──
    dx = results.get("dollar")
    if dx and dx.available:
        d = dx.data
        lines.append("### 美元指数")
        lines.append(f"- DXY: {d.get('dxy_current', 'N/A')}")
        lines.append(f"- 近1月涨跌幅: {d.get('dxy_1m_change_pct', 0):+.1f}%")
        lines.append(f"- 3年分位: {d.get('dxy_percentile_3y', 'N/A')}%")
        lines.append(f"- 近3月黄金-美元相关性: {d.get('gold_dxy_corr_3m', 'N/A')}")
        lines.append(f"- 趋势: {d.get('dxy_trend', 'N/A')}")
        lines.append("")

    # ── 美联储政策 ──
    fp = results.get("fed_policy")
    if fp and fp.available:
        d = fp.data
        lines.append("### 美联储政策")
        lines.append(f"- 联邦基金利率: {d.get('current_rate', 'N/A')}%")
        lines.append(f"- 1年变化: {d.get('rate_1y_change_bp', 0):+.0f}bp")
        lines.append(f"- 利率周期: {d.get('rate_cycle', 'N/A')}")
        lines.append(f"- 近6月趋势: {d.get('rate_trend', 'N/A')}")
        lines.append("")

    # ── 风险情绪 ──
    rs = results.get("risk_sentiment")
    if rs and rs.available:
        d = rs.data
        lines.append("### 市场风险情绪")
        lines.append(f"- VIX: {d.get('vix_current', 'N/A')}")
        lines.append(f"- 近1周变化: {d.get('vix_1w_change', 0):+.1f}")
        lines.append(f"- 1年分位: {d.get('vix_percentile_1y', 'N/A')}%")
        lines.append(f"- 风险区间: {d.get('risk_regime', 'N/A')}")
        lines.append("")

    return "\n".join(lines), skills


def build_flow_context(adapter: DataAdapter) -> tuple[str, list[SkillResult]]:
    """构建资金流向上下文。包含5个Skill的原始指标数据。"""
    skills = [
        get_cot_analysis(adapter),
        get_etf_flows(adapter),
        get_sge_premium(adapter),
        get_gdx_strength(adapter),
        get_central_bank(adapter),
    ]
    results = {sr.skill_id: sr for sr in skills}

    lines = ["## 资金流向数据", ""]

    # ── CFTC持仓 ──
    cot = results.get("cot")
    if cot and cot.available:
        d = cot.data
        lines.append("### CFTC投机持仓（最重要资金信号）")
        lines.append(f"- 非商业净多头: {d.get('net_long', 'N/A'):,}手")
        lines.append(f"- 周度变化: {d.get('net_long_1w_change', 0):+,}手 ({d.get('change_magnitude', '')})")
        lines.append(f"- 1年分位: {d.get('net_long_percentile_1y', 'N/A')}%")
        lines.append(f"- 4周趋势: {d.get('trend_4w', 'N/A')}")
        lines.append(f"- 最新报告日: {d.get('last_report_date', 'N/A')}")
        lines.append("")

    # ── ETF资金流 ──
    etf = results.get("etf_flows")
    if etf and etf.available:
        d = etf.data
        lines.append("### 黄金ETF资金流")
        lines.append(f"- AUM规模: {d.get('aum_billion', 'N/A')}B美元")
        lines.append(f"- 近1月变化: {d.get('aum_1m_change_pct', 0):+.1f}%")
        lines.append(f"- 近1周变化: {d.get('aum_1w_change_pct', 0):+.1f}%")
        lines.append(f"- 资金方向: {d.get('flow_direction', 'N/A')}")
        lines.append("")

    # ── SGE现货溢价 ──
    sge = results.get("sge_premium")
    if sge and sge.available:
        d = sge.data
        lines.append("### 国内实物需求（SGE现货溢价）")
        lines.append(f"- SGE现货: {d.get('sge_spot', 'N/A')}元/克")
        lines.append(f"- SHFE期货: {d.get('shfe_futures', 'N/A')}元/克")
        lines.append(f"- 期货{d.get('premium_type', '')}: {d.get('premium_yuan', 0):+.2f}元 ({d.get('premium_pct', 0):+.3f}%)")
        lines.append("")

    # ── GDX矿业股 ──
    gdx = results.get("gdx_strength")
    if gdx and gdx.available:
        d = gdx.data
        lines.append("### 矿业股领先指标（通常领先金价1-4周）")
        lines.append(f"- GDX近1月收益: {d.get('gdx_1m_return', 0):+.2f}%")
        lines.append(f"- 黄金近1月收益: {d.get('gold_1m_return', 0):+.2f}%")
        lines.append(f"- 相对表现差: {d.get('relative_performance', 0):+.2f}% (正=GDX跑赢)")
        lines.append(f"- GDX 20日EMA趋势: {d.get('gdx_trend_slope_20d', 0):+.2f}%")
        lines.append("")

    # ── 央行购金 ──
    cb = results.get("central_bank")
    if cb and cb.available:
        d = cb.data
        lines.append("### 全球央行购金（长期结构支撑）")
        lines.append(f"- 最新季度: {d.get('latest_quarter', 'N/A')}, 净购{d.get('latest_net_tons', 'N/A')}吨")
        lines.append(f"- 近4季均值: {d.get('avg_4q_tons', 'N/A')}吨")
        lines.append(f"- 历史均值: {d.get('hist_avg_tons', 'N/A')}吨")
        lines.append(f"- 趋势: {d.get('trend', 'N/A')}")
        lines.append("")

    return "\n".join(lines), skills


def build_season_context(adapter: DataAdapter) -> tuple[str, list[SkillResult]]:
    """构建季节性上下文。包含2个Skill的原始指标数据。"""
    from datetime import datetime

    skills = [
        get_seasonality(adapter),
        get_event_stats(adapter),
    ]
    results = {sr.skill_id: sr for sr in skills}

    today = datetime.now()
    month = today.month
    quarter = (month - 1) // 3 + 1

    lines = ["## 季节性背景", ""]
    lines.append(f"- 当前日期: {today.strftime('%Y-%m-%d')}")
    lines.append(f"- 当前月份: {month}月, 第{quarter}季度")
    lines.append("")

    # ── 月度季节性 ──
    se = results.get("seasonality")
    if se and se.available:
        d = se.data
        lines.append("### 月度历史规律")
        lines.append(f"- 当前月份: {d.get('current_month_name', 'N/A')}")
        lines.append(f"- 近5年胜率: {d.get('win_rate_5y', 0)*100:.0f}%")
        lines.append(f"- 近5年平均涨跌幅: {d.get('avg_return_5y', 0):+.1f}%")
        lines.append("")

    # ── 事件统计 ──
    ev = results.get("event_stats")
    if ev and ev.available:
        d = ev.data
        lines.append("### FOMC事件窗口")
        lines.append(f"- 下次FOMC: {d.get('next_fomc_date', 'N/A')}")
        lines.append(f"- 距下次FOMC: {d.get('days_to_fomc', 'N/A')}天")
        lines.append(f"- 上次FOMC: {d.get('last_fomc_date', 'N/A')}")
        lines.append(f"- 距上次FOMC: {d.get('days_since_fomc', 'N/A')}天")
        lines.append(f"- 历史FOMC前5日金价平均: {d.get('fomc_pre5d_avg', 0):+.2f}%")
        lines.append(f"- 历史FOMC后5日金价平均: {d.get('fomc_post5d_avg', 0):+.2f}%")
        lines.append(f"- 历史FOMC后5日胜率: {d.get('fomc_post5d_win_rate', 0)*100:.0f}%")
        lines.append(f"- 当前所处位置: {d.get('current_position', 'N/A')}")
        lines.append("")

    return "\n".join(lines), skills
