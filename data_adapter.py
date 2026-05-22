"""
数据源适配器 — 统一接口，屏蔽 Wind / tqsdk / yfinance+FRED 差异。
"""

import os
import time
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
import logging

from config import DATA_SOURCE, TQ_USERNAME, TQ_PASSWORD

logger = logging.getLogger("gold_analyzer.data_adapter")

# 持久化文件缓存的目录及默认 TTL
_YF_CACHE_DIR = Path(__file__).resolve().parent / "data" / "yf_cache"
_YF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
_YF_FILE_CACHE_TTL = 300  # 5 分钟，与 yfinance 限流窗口匹配

def _yf_file_load(key: str, ttl: int = _YF_FILE_CACHE_TTL):
    """从 pickle 文件读取缓存，过期返回 None。"""
    fpath = _YF_CACHE_DIR / f"{key}.pkl"
    if fpath.exists():
        try:
            age = time.time() - fpath.stat().st_mtime
            if age < ttl:
                with open(fpath, 'rb') as fh:
                    return pickle.load(fh)
        except Exception:
            pass
    return None

def _yf_file_save(key: str, data):
    """保存缓存到 pickle 文件。"""
    fpath = _YF_CACHE_DIR / f"{key}.pkl"
    try:
        with open(fpath, 'wb') as fh:
            pickle.dump(data, fh)
    except Exception as e:
        logger.warning(f"yf_cache_write_failed key={key}: {e}")

# 天勤 WebSocket 代理绕过 (websockets < 16.0 必须清空 all_proxy)
_TQ_PROXY_BYPASS_SET = False
_SAVED_PROXY = {}  # 保存系统代理设置，供 yfinance/urllib 使用

def _ensure_tq_proxy_bypass():
    """Configure proxy bypass for tqsdk WebSocket connections.

    tqsdk (websockets<16) crashes if any proxy env var is set.
    BUT the user may need a proxy (127.0.0.1:7890) for Yahoo Finance.
    Strategy: save proxy settings, clear for tqsdk, restore for yfinance.
    """
    global _TQ_PROXY_BYPASS_SET, _SAVED_PROXY
    if not _TQ_PROXY_BYPASS_SET:
        for v in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            if v in os.environ:
                _SAVED_PROXY[v] = os.environ.pop(v)
        os.environ["no_proxy"] = "*"
        os.environ["NO_PROXY"] = "*"
        _TQ_PROXY_BYPASS_SET = True


class DataAdapter:

    def __init__(self):
        self._tq_api = None
        self._tq_gold_symbol = None  # 缓存主力合约代码
        if DATA_SOURCE == "wind":
            self._init_wind()
        elif DATA_SOURCE == "tqsdk":
            self._init_tqsdk()
        elif DATA_SOURCE == "free":
            self._init_free()

    # ── 初始化 ────────────────────────────────────────────────────────

    def _init_wind(self):
        raise NotImplementedError("Wind backend: 在此实现 WindPy 初始化")

    def _init_tqsdk(self):
        _ensure_tq_proxy_bypass()
        if not TQ_USERNAME or TQ_PASSWORD == "your_tq_password":
            logger.warning("TQ_USERNAME/TQ_PASSWORD not configured, falling back to mock")
            self._init_free_safe()
            return
        # 在独立线程中创建 TqApi，避免与 FastAPI event loop 冲突
        import threading
        self._tq_lock = threading.Lock()
        ready = threading.Event()
        err = []
        def _connect():
            try:
                from tqsdk import TqApi, TqAuth
                self._tq_api = TqApi(auth=TqAuth(TQ_USERNAME, TQ_PASSWORD))
            except Exception as e:
                err.append(e)
            finally:
                ready.set()
        t = threading.Thread(target=_connect, daemon=True)
        t.start()
        ready.wait(timeout=15)
        if err:
            logger.error(f"tqsdk init failed: {err[0]}")
        elif self._tq_api is not None:
            logger.info("tqsdk connected successfully")
        # tqsdk mode also initializes yfinance for macro/ETF/GDX data
        self._init_free_safe()

    def _init_free_safe(self):
        """Init yfinance backend; never raises."""
        try:
            self._init_free()
        except Exception:
            logger.warning("yfinance init failed, macro/flow data will use mock")

    def _init_free(self):
        import yfinance as yf
        self._yf = yf
        self._usdcny = None
        self._free_cache = {}  # key → (timestamp, data, ttl)
        self._free_cache_default_ttl = 300  # 5 min
        logger.info("free backend (yfinance) ready")

    # ── 缓存 + 数据获取 ──────────────────────────────────────────────

    _YF_BATCH_SYMBOLS = ["DX-Y.NYB", "^VIX", "^IRX", "^TNX", "^FVX", "GLD", "GDX"]
    _yf_last_fetch_time = 0.0  # class-level throttle
    _yf_fetch_lock = None      # lazily initialized in _init_free

    def _yf_direct_fetch(self, symbol: str, period: str = "1y") -> pd.Series:
        """Direct Yahoo Finance chart API call via urllib.

        Temporarily restores proxy env vars (cleared by tqsdk) so Yahoo
        requests can route through the user's proxy (127.0.0.1:7890).
        """
        import urllib.request, json, threading
        # Thread-safe throttle: ensure at least 500ms between calls
        if DataAdapter._yf_fetch_lock is None:
            DataAdapter._yf_fetch_lock = threading.Lock()
        with DataAdapter._yf_fetch_lock:
            elapsed = time.time() - DataAdapter._yf_last_fetch_time
            if elapsed < 0.5:
                time.sleep(0.5 - elapsed)
            DataAdapter._yf_last_fetch_time = time.time()
        range_map = {"1mo": "1mo", "3mo": "3mo", "1y": "1y", "3y": "3y", "5y": "5y"}
        range_val = range_map.get(period, period)
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
               f"?interval=1d&range={range_val}")

        # Restore proxy + clear no_proxy for this call (tqsdk sets no_proxy=*)
        old = {}
        for k, v in _SAVED_PROXY.items():
            old[k] = os.environ.get(k)
            os.environ[k] = v
        # Remove no_proxy so urllib actually uses the proxy for Yahoo
        for nk in ("no_proxy", "NO_PROXY"):
            old[nk] = os.environ.get(nk)
            os.environ.pop(nk, None)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                body = json.loads(resp.read().decode())
        finally:
            for k, prev in old.items():
                if prev is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = prev

        result = body["chart"]["result"][0]
        timestamps = result["timestamp"]
        quotes = result["indicators"]["quote"][0]
        closes = pd.Series(quotes["close"], index=pd.to_datetime(timestamps, unit="s"))
        closes = closes.dropna()
        if closes.empty:
            raise RuntimeError(f"Yahoo chart API returned empty Close data for {symbol}")
        return closes

    def _yf_direct_fetch_ohlc(self, symbol: str, period: str = "1y") -> pd.DataFrame:
        """Direct Yahoo Finance chart API — returns OHLCV DataFrame with DatetimeIndex."""
        import urllib.request, json, threading
        # Thread-safe throttle
        if DataAdapter._yf_fetch_lock is None:
            DataAdapter._yf_fetch_lock = threading.Lock()
        with DataAdapter._yf_fetch_lock:
            elapsed = time.time() - DataAdapter._yf_last_fetch_time
            if elapsed < 0.5:
                time.sleep(0.5 - elapsed)
            DataAdapter._yf_last_fetch_time = time.time()
        range_map = {"1mo": "1mo", "3mo": "3mo", "1y": "1y", "3y": "3y", "5y": "5y"}
        range_val = range_map.get(period, period)
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
               f"?interval=1d&range={range_val}")

        old = {}
        for k, v in _SAVED_PROXY.items():
            old[k] = os.environ.get(k)
            os.environ[k] = v
        for nk in ("no_proxy", "NO_PROXY"):
            old[nk] = os.environ.get(nk)
            os.environ.pop(nk, None)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                body = json.loads(resp.read().decode())
        finally:
            for k, prev in old.items():
                if prev is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = prev

        result = body["chart"]["result"][0]
        timestamps = pd.to_datetime(result["timestamp"], unit="s")
        quotes = result["indicators"]["quote"][0]
        df = pd.DataFrame({
            "open":   quotes["open"],
            "high":   quotes["high"],
            "low":    quotes["low"],
            "close":  quotes["close"],
            "volume": quotes.get("volume", [0] * len(timestamps)),
        }, index=timestamps)
        df = df.dropna(subset=["close"])
        if df.empty:
            raise RuntimeError(f"Yahoo chart API returned empty data for {symbol}")
        return df

    def _yf_cached_or_fetch(self, symbol: str, cache_key: str, fetcher, ttl: int = None):
        """Multi-tier cache: memory → file → stale file → fetcher."""
        if ttl is None:
            ttl = self._free_cache_default_ttl

        # 1) 内存缓存
        entry = self._free_cache.get(cache_key)
        if entry is not None:
            ts, data, _ = entry
            if time.time() - ts < ttl:
                return data

        # 2) 文件缓存（key 级，跨实例共享）
        file_cached = _yf_file_load(cache_key, ttl=ttl)
        if file_cached is not None:
            self._free_cache[cache_key] = (time.time(), file_cached, ttl)
            return file_cached

        # 3) 执行 fetcher
        try:
            data = fetcher()
        except Exception:
            # 过期文件缓存兜底
            stale = _yf_file_load(cache_key, ttl=999999)
            if stale is not None:
                logger.warning(f"fetcher_failed_stale_cache key={cache_key}")
                self._free_cache[cache_key] = (time.time(), stale, ttl)
                return stale
            raise

        _yf_file_save(cache_key, data)
        self._free_cache[cache_key] = (time.time(), data, ttl)
        return data

    def _get_usdcny(self) -> float:
        if self._usdcny is not None:
            return self._usdcny
        try:
            closes = self._yf_direct_fetch("CNY=X", period="5d")
            if len(closes) > 0:
                self._usdcny = float(closes.iloc[-1])
                return self._usdcny
        except Exception:
            logger.warning("Failed to fetch USD/CNY, using default 7.25")
        return 7.25

    OUNCE_TO_GRAM = 31.1035

    def _comex_to_rmb_per_gram(self, usd_per_oz: float) -> float:
        return round(usd_per_oz * self._get_usdcny() / self.OUNCE_TO_GRAM, 1)

    # ══════════════════════════════════════════════════════════════════
    # 公开接口
    # ══════════════════════════════════════════════════════════════════

    def get_gold_daily(self, years: int = 5) -> pd.DataFrame:
        """黄金历史日K线。DatetimeIndex, cols: open,high,low,close,volume"""
        try:
            if DATA_SOURCE == "wind":
                return self._gold_daily_wind(years)
            if DATA_SOURCE == "tqsdk" and self._tq_api is not None:
                try:
                    return self._gold_daily_tq(years)
                except Exception:
                    logger.warning("tqsdk gold_daily failed, trying free backend")
                    return self._gold_daily_free(years)
            if DATA_SOURCE == "free":
                return self._gold_daily_free(years)
        except Exception:
            logger.warning("Real data source failed, falling back to mock", exc_info=True)
        return self._mock_gold_daily(years)

    def get_sge_spot(self) -> float:
        """SGE Au9999 现货价（人民币/克）"""
        try:
            if DATA_SOURCE == "wind":
                return self._sge_spot_wind()
            if DATA_SOURCE == "tqsdk" and self._tq_api is not None:
                try:
                    return self._sge_spot_tq()
                except Exception:
                    logger.warning("tqsdk sge_spot failed, trying free backend")
                    return self._sge_spot_free()
            if DATA_SOURCE == "free":
                return self._sge_spot_free()
        except Exception:
            logger.warning("SGE spot real data failed, falling back", exc_info=True)
        return self._mock_gold_daily(1)["close"].iloc[-1]

    def get_shfe_futures(self) -> float:
        """SHFE 黄金主力期货价（人民币/克）"""
        try:
            if DATA_SOURCE == "wind":
                return self._shfe_futures_wind()
            if DATA_SOURCE == "tqsdk" and self._tq_api is not None:
                try:
                    return self._shfe_futures_tq()
                except Exception:
                    logger.warning("tqsdk shfe_futures failed, trying free backend")
                    return self._shfe_futures_free()
            if DATA_SOURCE == "free":
                return self._shfe_futures_free()
        except Exception:
            logger.warning("SHFE futures real data failed, falling back", exc_info=True)
        spot = self.get_sge_spot()
        return round(spot * 1.005 + np.random.normal(0, 2), 1)

    def get_macro_series(self, field: str, years: int = 3) -> pd.Series:
        try:
            if DATA_SOURCE == "wind":
                return self._macro_wind(field, years)
            if DATA_SOURCE in ("tqsdk", "free") and hasattr(self, '_yf') and self._yf is not None:
                return self._macro_free(field, years)
        except Exception:
            logger.warning(f"Macro series {field} failed, falling back to mock", exc_info=True)
        return self._mock_macro(field, years)

    def get_cot_data(self, weeks: int = 52) -> pd.DataFrame:
        if DATA_SOURCE in ("tqsdk", "free"):
            try:
                return self._cot_free(weeks)
            except Exception:
                logger.warning("COT download/parse failed, falling back to mock", exc_info=True)
        return self._mock_cot(weeks)

    def get_etf_aum(self) -> pd.DataFrame:
        if DATA_SOURCE in ("tqsdk", "free") and hasattr(self, '_yf') and self._yf is not None:
            try:
                return self._etf_aum_free()
            except Exception:
                logger.warning("ETF AUM free failed, falling back to mock", exc_info=True)
        return self._mock_etf_aum()

    def get_gdx_daily(self, months: int = 3) -> pd.DataFrame:
        if DATA_SOURCE in ("tqsdk", "free") and hasattr(self, '_yf') and self._yf is not None:
            try:
                return self._gdx_daily_free(months)
            except Exception:
                logger.warning("GDX free failed, falling back to mock", exc_info=True)
        return self._mock_gdx(months)

    def get_central_bank_purchases(self) -> pd.DataFrame:
        # WGC data requires paid subscription; always fall back to mock
        return self._mock_central_bank()

    # ══════════════════════════════════════════════════════════════════
    # TqSdk 实现
    # ══════════════════════════════════════════════════════════════════

    def _ensure_tq_symbol(self) -> str:
        """动态获取黄金主力合约代码，缓存结果。"""
        if self._tq_gold_symbol is not None:
            return self._tq_gold_symbol
        cont = self._tq_api.query_cont_quotes("SHFE", "au")
        if cont:
            self._tq_gold_symbol = cont[0] if isinstance(cont, list) else cont
            logger.info(f"tqsdk gold main contract: {self._tq_gold_symbol}")
        else:
            self._tq_gold_symbol = "SHFE.au2606"
            logger.warning("query_cont_quotes returned empty, using SHFE.au2606")
        return self._tq_gold_symbol

    def _tq_kline_to_df(self, ks, years: int) -> pd.DataFrame:
        """将 TqDataFrame 转换为统一格式的 pandas DataFrame。"""
        dt_ns = ks["datetime"].values
        dt_index = pd.to_datetime(dt_ns, unit="ns", utc=True).tz_convert("Asia/Shanghai")
        df = pd.DataFrame({
            "open": ks["open"].values,
            "high": ks["high"].values,
            "low": ks["low"].values,
            "close": ks["close"].values,
            "volume": ks["volume"].values,
        }, index=dt_index)
        # Filter out padding rows (tqsdk fills with epoch 0)
        cutoff = pd.Timestamp("2015-01-01", tz="Asia/Shanghai")
        df = df[df.index >= cutoff]
        if len(df) == 0:
            raise RuntimeError("tqsdk: all kline rows filtered (bad timestamps)")
        df["date"] = [d.strftime("%Y-%m-%d") for d in df.index]
        return df

    def _gold_daily_tq(self, years):
        sym = self._ensure_tq_symbol()
        n_bars = min(years * 250, 8000)
        ks = self._tq_api.get_kline_serial(sym, 86400, data_length=n_bars)
        deadline = time.time() + 15
        with self._tq_lock:
            while time.time() < deadline:
                self._tq_api._wait_update(deadline=deadline)
                if len(ks) > 0:
                    break
        if len(ks) == 0:
            raise RuntimeError(f"tqsdk: no kline data for {sym}")
        return self._tq_kline_to_df(ks, years)

    def _sge_spot_tq(self):
        sym = self._ensure_tq_symbol()
        ks = self._tq_api.get_kline_serial(sym, 60, data_length=2)
        deadline = time.time() + 10
        with self._tq_lock:
            self._tq_api._wait_update(deadline=deadline)
        if len(ks) > 0:
            return float(ks["close"].values[-1])
        raise RuntimeError("tqsdk: no spot data")

    def _shfe_futures_tq(self):
        return self._sge_spot_tq()

    # ══════════════════════════════════════════════════════════════════
    # yfinance 实现
    # ══════════════════════════════════════════════════════════════════

    def _gold_daily_free(self, years):
        period = {1: "1y", 3: "3y", 5: "5y", 10: "10y"}.get(years, f"{years}y")
        cache_key = f"gold_gc_ohlc_{years}y"
        usdcny = self._get_usdcny()
        ounce_to_gram = self.OUNCE_TO_GRAM
        def fetcher():
            df = self._yf_direct_fetch_ohlc("GC=F", period=period)
            for col in ["open", "high", "low", "close"]:
                df[col] = df[col] * usdcny / ounce_to_gram
            df.index = df.index.tz_localize(None)
            df["date"] = [d.strftime("%Y-%m-%d") for d in df.index]
            return df
        return self._yf_cached_or_fetch("GC=F", cache_key, fetcher)

    def _sge_spot_free(self):
        def fetcher():
            closes = self._yf_direct_fetch("GC=F", period="5d")
            return self._comex_to_rmb_per_gram(float(closes.iloc[-1]))
        return self._yf_cached_or_fetch("GC=F", "sge_spot", fetcher, ttl=300)

    def _shfe_futures_free(self):
        return round(self._sge_spot_free() * 1.002 + np.random.normal(0, 0.5), 1)

    def _macro_free(self, field, years):
        ticker_map = {
            "dxy": "DX-Y.NYB", "vix": "^VIX",
            "fed_funds_rate": "^IRX", "real_rate_10y": "^TNX", "breakeven_5y": "^FVX",
        }
        symbol = ticker_map.get(field)
        if symbol is None:
            return self._mock_macro(field, years)
        cache_key = f"macro_{symbol}_{years}y"
        def fetcher():
            return self._yf_direct_fetch(symbol, period=f"{years}y")
        return self._yf_cached_or_fetch(symbol, cache_key, fetcher)

    def _cot_free(self, weeks):
        """Download CFTC legacy COT report, parse gold speculative net positions.

        Downloads annual zip files from CFTC, extracts gold (commodity code 088,
        excluding MICRO GOLD) noncommercial net long positions.
        Results cached for 30 min via file cache. Falls back to mock on failure.
        """
        cache_key = f"cot_{weeks}w"
        def fetcher():
            import zipfile, io, urllib.request, csv

            current_year = datetime.now().year
            all_rows = []

            for year in (current_year, current_year - 1):
                url = f"https://www.cftc.gov/files/dea/history/deacot{year}.zip"
                try:
                    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        raw = resp.read()
                except Exception as e:
                    logger.warning(f"COT download failed for {year}: {e}")
                    continue

                try:
                    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                        txt_names = [n for n in zf.namelist() if n.endswith('.txt')]
                        if not txt_names:
                            continue
                        content = zf.read(txt_names[0]).decode('utf-8', errors='replace')
                except Exception as e:
                    logger.warning(f"COT unzip/read failed for {year}: {e}")
                    continue

                reader = csv.reader(content.splitlines())
                next(reader, [])  # skip header

                for row in reader:
                    if len(row) < 10:
                        continue
                    name = row[0]
                    ccode = row[6].strip() if len(row) > 6 else ''
                    if ccode != '088' or 'MICRO GOLD' in name.upper():
                        continue

                    date_str = row[2]
                    nc_long = int(row[8]) if row[8].strip() else 0
                    nc_short = int(row[9]) if row[9].strip() else 0
                    all_rows.append({
                        'date': date_str,
                        'net_long': nc_long - nc_short,
                    })

            if not all_rows:
                raise RuntimeError("No gold COT data found in downloaded files")

            df = pd.DataFrame(all_rows)
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            df = df.dropna(subset=['date']).sort_values('date')
            df['date'] = df['date'].dt.strftime('%Y-%m-%d')

            if len(df) > weeks:
                df = df.iloc[-weeks:]

            logger.info(f"COT data loaded: {len(df)} weeks, {df['date'].iloc[0]} ~ {df['date'].iloc[-1]}")
            return df.reset_index(drop=True)

        return self._yf_cached_or_fetch("COT", cache_key, fetcher, ttl=1800)

    def _etf_aum_free(self):
        cache_key = "etf_aum_gld"
        def fetcher():
            closes = self._yf_direct_fetch("GLD", period="1y")
            aum_billion = closes.values * 0.024
            dates = [d.strftime("%Y-%m-%d") for d in closes.index]
            return pd.DataFrame({"date": dates, "aum_billion": aum_billion})
        return self._yf_cached_or_fetch("GLD", cache_key, fetcher)

    def _gdx_daily_free(self, months):
        cache_key = f"gdx_{months}m"
        period_map = {1: "1mo", 3: "3mo", 6: "6mo"}
        period_str = period_map.get(months, f"{months}mo")
        def fetcher():
            closes = self._yf_direct_fetch("GDX", period=period_str)
            return pd.DataFrame({"close": closes.values}, index=closes.index)
        return self._yf_cached_or_fetch("GDX", cache_key, fetcher)

    # ══════════════════════════════════════════════════════════════════
    # Wind / 其他 stubs
    # ══════════════════════════════════════════════════════════════════

    def _gold_daily_wind(self, years): raise NotImplementedError
    def _sge_spot_wind(self): raise NotImplementedError
    def _shfe_futures_wind(self): raise NotImplementedError
    def _macro_wind(self, field, years): raise NotImplementedError

    # ══════════════════════════════════════════════════════════════════
    # Mock 实现
    # ══════════════════════════════════════════════════════════════════

    def _mock_gold_daily(self, years):
        n = years * 250
        dates = pd.bdate_range(end=datetime.today(), periods=n)
        m = len(dates)
        np.random.seed(42)
        rets = np.random.normal(0.0003, 0.008, m)
        close = pd.Series(2800 * np.exp(np.cumsum(rets)), index=dates)
        df = pd.DataFrame({
            "open": close * np.random.uniform(0.999, 1.001, m),
            "high": close * np.random.uniform(1.002, 1.010, m),
            "low": close * np.random.uniform(0.990, 0.998, m),
            "close": close,
            "volume": np.random.randint(50000, 200000, m),
        })
        df["date"] = [d.strftime("%Y-%m-%d") for d in dates]
        return df

    def _mock_macro(self, field, years):
        n = years * 252
        dates = pd.bdate_range(end=datetime.today(), periods=n)
        m = len(dates)
        params = {
            "real_rate_10y": (2.1, 0.03), "breakeven_5y": (2.4, 0.01),
            "fed_funds_rate": (4.25, 0.005), "dxy": (103.0, 0.2), "vix": (18.0, 0.5),
        }
        mu, sigma = params.get(field, (100.0, 1.0))
        np.random.seed(hash(field) % 999)
        vals = mu + np.cumsum(np.random.normal(0, sigma, m))
        return pd.Series(vals, index=dates, name=field).ffill()

    def _mock_cot(self, weeks):
        dates = pd.date_range(end=datetime.today(), periods=weeks, freq="W-FRI")
        m = len(dates)
        np.random.seed(10)
        net = 180000 + np.cumsum(np.random.normal(0, 4000, m))
        return pd.DataFrame({"date": dates, "net_long": net.astype(int)})

    def _mock_etf_aum(self):
        dates = pd.bdate_range(end=datetime.today(), periods=252)
        m = len(dates)
        np.random.seed(20)
        aum = 80 + np.cumsum(np.random.normal(0, 0.3, m))
        return pd.DataFrame({"date": dates, "aum_billion": aum})

    def _mock_gdx(self, months):
        n = months * 21
        dates = pd.bdate_range(end=datetime.today(), periods=n)
        m = len(dates)
        np.random.seed(99)
        rets = np.random.normal(0.0005, 0.015, m)
        return pd.DataFrame({"close": 40 * np.exp(np.cumsum(rets))}, index=dates)

    def _mock_central_bank(self):
        return pd.DataFrame({
            "quarter": ["2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1"],
            "net_tons": [290, 183, 186, 333, 244],
        })
