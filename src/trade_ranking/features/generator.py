import pandas as pd
import numpy as np
from typing import Dict, List, Optional

class FeatureGenerator:
    def __init__(self, config: Dict):
        self.config = config
        self.features_config = config.get("features", {})
        
    def generate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculates technical features from OHLCV data (Panel or Single)."""
        if df.empty:
            return df
        
        df = df.copy()
        
        # Ensure we handle multiple symbols correctly
        # If 'symbol' column exists, group by it. If not, assume single stock.
        grouper = df.groupby('symbol') if 'symbol' in df.columns else None
        
        # Helper to apply func
        def apply_grouped(col, func):
            if grouper:
                return grouper[col].apply(func)
            return func(df[col])

        # Returns
        for window in self.features_config.get("returns", [1, 5, 20]):
            if grouper:
                df[f'return_{window}d'] = grouper['close'].pct_change(window)
            else:
                df[f'return_{window}d'] = df['close'].pct_change(window)
            
        # Moving Averages
        for window in self.features_config.get("ma", [5, 20, 60]):
            if grouper:
                df[f'ma_{window}d'] = grouper['close'].transform(lambda x: x.rolling(window=window).mean())
                # Volume MA
                if window == 5:
                     df['volume_ma_5d'] = grouper['volume'].transform(lambda x: x.rolling(5).mean())
            else:
                df[f'ma_{window}d'] = df['close'].rolling(window=window).mean()
                if window == 5:
                    df['volume_ma_5d'] = df['volume'].rolling(5).mean()

            # Relative to MA (price location vs MA)
            df[f'close_div_ma_{window}d'] = df['close'] / df[f'ma_{window}d']
            
        # Volatility
        vol_window = self.features_config.get("volatility_window", 20)
        if grouper:
            df['volatility'] = grouper['close'].pct_change().rolling(window=vol_window).std().reset_index(0, drop=True)
            # Rolling with groupby sometimes returns multi-index? 
            # transform() is safer for keeping alignment
            df['volatility'] = grouper['close'].transform(lambda x: x.pct_change().rolling(window=vol_window).std())
        else:
            df['volatility'] = df['close'].pct_change().rolling(window=vol_window).std()
        
        # Volume features
        # Calculated in MA loop mostly.
        if 'volume_ma_5d' in df.columns:
            df['volume_ratio'] = df['volume'] / df['volume_ma_5d']
        
        return df

    def generate_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculates future return labels."""
        if df.empty:
            return df
            
        df = df.copy()
        horizon = self.features_config.get("target_horizon", 5)
        
        grouper = df.groupby('symbol') if 'symbol' in df.columns else None

        # T+5 close / T close - 1
        if grouper:
             df['target_return'] = grouper['close'].shift(-horizon) / df['close'] - 1.0
        else:
             df['target_return'] = df['close'].shift(-horizon) / df['close'] - 1.0
        
        return df

    def generate_sector_features(self, df: pd.DataFrame, sector_info: pd.DataFrame) -> pd.DataFrame:
        """Calculates sector-based features."""
        if df.empty or sector_info.empty:
            return df
        
        # Merge sector info
        # sector_info: [symbol, sector]
        # We need to ensure we don't duplicate rows if multiple sectors. 
        # Assuming 1 sector per symbol for now (Task B requirements).
        df = df.merge(sector_info[['symbol', 'sector']], on='symbol', how='left')
        
        # Calculate Sector Average Returns
        # We need to compute this day by day.
        # Group by [date, sector] and mean of returns
        
        # Check if we have return columns
        ret_cols = [c for c in df.columns if c.startswith('return_')]
        if not ret_cols:
            return df

        # We need to temporarily reset index to get date column if it's index
        is_index_date = 'date' not in df.columns
        if is_index_date:
            df = df.reset_index().rename(columns={'index': 'date'})

        # Groupby
        for col in ret_cols:
            suffix = col.replace('return_', '') # e.g. 1d
            # Calculate mean per sector per date
            # transform('mean') keeps the shape aligned
            sector_avg = df.groupby(['date', 'sector'])[col].transform('mean')
            df[f'sector_ret_{suffix}'] = sector_avg
            
            # Relative Strength
            df[f'rel_strength_{suffix}'] = df[col] - df[f'sector_ret_{suffix}']

        # Sector Volatility (Average of stock volatilities in sector? or Volatility of sector index?)
        # Specification says "Sector Volatility". 
        # Simple approach: Average of individual volatilities in the sector.
        if 'volatility' in df.columns:
            df['sector_vol'] = df.groupby(['date', 'sector'])['volatility'].transform('mean')

        # Restore index if we reset it
        if is_index_date:
            df.set_index('date', inplace=True)
            
        return df

    def process(self, df: pd.DataFrame, sector_info: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Runs feature generation pipeline."""
        df = self.generate_features(df)
        
        if sector_info is not None:
            df = self.generate_sector_features(df, sector_info)
            
        df = self.generate_labels(df)
        
        # Drop NaN rows created by rolling windows or shifting
        # Note: In production training, be careful not to drop 'target' NaNs if you want to predict on them (but you can't train on them)
        # For training generation, we usually drop NaNs.
        # For inference, we keep them (except features must be present).
        return df
