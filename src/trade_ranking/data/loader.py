import os
import time
import logging
import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Union
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

# Try importing futu; handle failure gracefully if not installed yet (though it should be)
try:
    from futu import *
except ImportError:
    logger.warning("futu-api not found. Real mode will fail if selected.")

class BaseDataLoader(ABC):
    """Abstract base class for data loaders."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.project_config = config.get("project", {})
        self.data_dir = self.project_config.get("data_dir", "./data")
        self.raw_dir = os.path.join(self.data_dir, self.project_config.get("raw_data_subdir", "raw"))
        self.processed_dir = os.path.join(self.data_dir, self.project_config.get("processed_data_subdir", "processed"))
        
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)

    @abstractmethod
    def fetch_universe(self) -> pd.DataFrame:
        """Returns a DataFrame of universe symbols with metadata (symbol, name, etc.)."""
        pass

    @abstractmethod
    def fetch_ohlcv(self, symbols: List[str], start_date: str, end_date: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        """Fetches OHLCV data for multiple symbols. Returns dict {symbol: df}."""
        pass
    
    @abstractmethod
    def fetch_sector_info(self, symbols: List[str]) -> pd.DataFrame:
        """
        Fetches sector/plate information for symbols.
        Returns DF with columns: [symbol, sector, plate_id, ...]
        """
        pass

    def save_raw(self, symbol: str, df: pd.DataFrame):
        """Saves raw data to CSV."""
        if df.empty:
            return
        path = os.path.join(self.raw_dir, f"{symbol}.csv")
        
        # Incremental update: Load existing, merge, save
        if os.path.exists(path):
            existing_df = pd.read_csv(path, index_col=0, parse_dates=True)
            # Combine
            combined = pd.concat([existing_df, df])
            # Drop duplicates by index (date), keep last (latest)
            combined = combined[~combined.index.duplicated(keep='last')].sort_index()
            combined.to_csv(path)
        else:
            df.to_csv(path)
    
    def load_raw(self, symbol: str) -> pd.DataFrame:
        """Loads raw data from local storage."""
        path = os.path.join(self.raw_dir, f"{symbol}.csv")
        if not os.path.exists(path):
            return pd.DataFrame()
        return pd.read_csv(path, index_col=0, parse_dates=True)

    def get_latest_date(self, symbol: str) -> Optional[str]:
        """Returns the latest date in the raw file, or None."""
        df = self.load_raw(symbol)
        if df.empty:
            return None
        return str(df.index.max().date())

class MoomooDataLoader(BaseDataLoader):
    """Implementation for Moomoo API."""
    
    def __init__(self, config: Dict):
        super().__init__(config)
        self.moomoo_config = config.get("moomoo", {})
        self.host = self.moomoo_config.get("host", "127.0.0.1")
        self.port = self.moomoo_config.get("port", 11111)
        self.markets = self.moomoo_config.get("markets", ["US"])
        self.ctx = None
        logger.info(f"Initialized MoomooDataLoader (Configured for {self.host}:{self.port})")

    def _get_context(self):
        """Lazy initialization of OpenQuoteContext."""
        if self.ctx is None:
            logger.info(f"Connecting to OpenD at {self.host}:{self.port}...")
            try:
                self.ctx = OpenQuoteContext(host=self.host, port=self.port)
            except Exception as e:
                logger.error(f"Failed to connect to OpenD: {e}")
                raise e
        return self.ctx

    def close(self):
        if self.ctx:
            self.ctx.close()
            self.ctx = None

    def fetch_universe(self) -> pd.DataFrame:
        """Fetches list of stocks for configured markets."""
        ctx = self._get_context()
        all_stocks = []
        
        # Map config markets to Futu market constants if needed
        # For simplicity, assuming simple strings "US", "HK" work or mapped manually
        market_map = {
            "US": Market.US,
            "HK": Market.HK,
            "JP": Market.JP
        }
        
        for m_str in self.markets:
            market = market_map.get(m_str, Market.US)
            ret, data = ctx.get_stock_basicinfo(market, StockType.STOCK)
            if ret == RET_OK:
                all_stocks.append(data)
            else:
                logger.error(f"Error fetching universe for {m_str}: {data}")
        
        if not all_stocks:
            return pd.DataFrame(columns=['code', 'name', 'stock_type'])
            
        return pd.concat(all_stocks)

    def fetch_ohlcv(self, symbols: List[str], start_date: str, end_date: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        """
        Fetches K-line data. 
        Note: Futu request_history_kline usually handles one or batched.
        We will iterate for safety in this initial implementation.
        """
        ctx = self._get_context()
        results = {}
        
        for symbol in symbols:
            # Determine start_date (incremental logic should be handled by caller or here)
            # Here we just fetch what is requested.
            
            # K-Type Day
            # Note: request_history_kline can be slow for many stocks.
            # In Phase 1, we do this simply.
            ret, data, page_req_key = ctx.request_history_kline(
                symbol, 
                start=start_date, 
                end=end_date, 
                ktype=KLType.K_DAY, 
                autype=AuType.QFQ # Forward adjusted
            )
            
            if ret == RET_OK:
                # Rename columns to standard lowercase
                # Futu returns: code, time_key, open, close, high, low, volume, turnover...
                # We need index to be Datetime
                data['date'] = pd.to_datetime(data['time_key'])
                data.set_index('date', inplace=True)
                # Select/Rename cols
                data = data[['open', 'high', 'low', 'close', 'volume']]
                results[symbol] = data
            else:
                logger.warning(f"Failed to fetch {symbol}: {data}")
                
            time.sleep(0.1) # Rate limit protection placeholder
            
        return results

    def fetch_sector_info(self, symbols: List[str]) -> pd.DataFrame:
        """Get Plate info for symbols."""
        ctx = self._get_context()
        # Implementation in Task B
        logger.warning("Sector info fetching not implemented yet in Real Loader.")
        return pd.DataFrame()

class MockDataLoader(BaseDataLoader):
    """Generates synthetic data for testing pipelines."""
    
    def fetch_universe(self) -> pd.DataFrame:
        # Return DF to match new interface
        df = pd.DataFrame({
            "code": ["MOCK_AAPL", "MOCK_MSFT", "MOCK_GOOGL", "MOCK_AMZN", "MOCK_TSLA"],
            "name": ["Apple", "Microsoft", "Google", "Amazon", "Tesla"]
        })
        return df

    def fetch_ohlcv(self, symbols: List[str], start_date: str, end_date: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        results = {}
        for symbol in symbols:
            results[symbol] = self._generate_one(start_date, end_date)
        return results

    def fetch_sector_info(self, symbols: List[str]) -> pd.DataFrame:
        # Assign random sectors
        sectors = ["Technology", "Consumer", "Financial", "Energy"]
        data = []
        for s in symbols:
            data.append({
                "symbol": s,
                "sector": np.random.choice(sectors),
                "plate_id": "NA"
            })
        return pd.DataFrame(data)

    def _generate_one(self, start_date: str, end_date: Optional[str]) -> pd.DataFrame:
        logger.info(f"Generating mock data from {start_date}")
        start_bt = pd.to_datetime(start_date)
        end_bt = pd.to_datetime(end_date) if end_date else datetime.now()
        dates = pd.date_range(start=start_bt, end=end_bt, freq='B')
        
        n = len(dates)
        if n == 0: return pd.DataFrame()
        
        price = 100.0
        data = []
        for _ in range(n):
            price = max(price + np.random.randn() * 2, 1.0)
            high = price + abs(np.random.randn())
            low = price - abs(np.random.randn())
            close = price + np.random.randn() * 0.5
            vol = np.random.randint(1000, 100000)
            data.append([price, high, low, close, vol])
            
        df = pd.DataFrame(data, columns=['open', 'high', 'low', 'close', 'volume'], index=dates)
        return df

def get_data_loader(config: Dict) -> BaseDataLoader:
    # Use config 'mode' or explicitly passed logic
    mode = config.get("project", {}).get("mode", "mock")
    if mode == "real":
        return MoomooDataLoader(config)
    return MockDataLoader(config)

