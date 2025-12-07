
import pandas as pd
import numpy as np
import logging
from typing import Dict, Optional, List

logger = logging.getLogger(__name__)

class BacktestEngine:
    """
    Simple Vectorized Backtester for Top-K Strategy.
    Assumes Daily Rebalancing (Hold 1 Day) for simplicity in Phase 1/2.
    """
    def __init__(self, config: Dict):
        self.config = config
        self.backtest_config = config.get("backtest", {})
        self.top_k = self.backtest_config.get("top_k", 10)
        self.transaction_cost = self.backtest_config.get("transaction_cost", 0.001) # 10bps
        self.initial_capital = self.backtest_config.get("initial_capital", 1000000.0)

    def run(self, market_data: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
        """
        Runs the backtest.
        
        Args:
            market_data: DataFrame with index Date, must contain columns: symbol, close, (open/return if needed).
                         We assume 'return_1d' is present or we calculate it from 'close'.
            scores: DataFrame with [date, symbol, score].
            
        Returns:
            DataFrame containing daily portfolio metrics (value, return, etc).
        """
        logger.info(f"Running backtest with Top-K={self.top_k}, Cost={self.transaction_cost}")
        
        # Merge scores with market data to get returns
        # market_data should be Panel: Date index (or column), Symbol, Return
        
        df = market_data.copy()
        if 'date' not in df.columns:
            df = df.reset_index()
            # If after reset index is 'index', rename to date
            if 'date' not in df.columns and 'index' in df.columns:
                df.rename(columns={'index': 'date'}, inplace=True)
                
        # Ensure dates are compatible
        df['date'] = pd.to_datetime(df['date'])
        scores['date'] = pd.to_datetime(scores['date'])
        
        # Avoid column collision if market_data already has score
        if 'score' in df.columns:
            df = df.drop(columns=['score'])
            
        # Merge
        merged = pd.merge(df, scores[['date', 'symbol', 'score']], on=['date', 'symbol'], how='inner')
        
        if merged.empty:
            logger.warning("No overlapping data between market data and scores.")
            return pd.DataFrame()
        
        # Determine Daily Returns (Next Day Return)
        # Strategy: At Close of Day T, we have Scores. We buy Top-K.
        # We hold until Close of Day T+1.
        # Return = (Close[T+1] / Close[T]) - 1 = return_1d shifted back?
        # Usually 'return_1d' in feature gen is (Close[T] / Close[T-1]) - 1.
        # So Return for trade on Day T (executed at T close) is return_1d of Day T+1.
        # We need to ensure we align the return correctly.
        # Simplest: Buy at Open T+1, Sell Close T+1? Or Buy Close T, Sell Close T+1.
        # "Swing Trade" usually implies holding overnight. Buy Close T.
        # So we need the return from T to T+1.
        # In our dataframe, 'return_1d' at T is (C[T]/C[T-1]-1).
        # So return from T to T+1 is 'return_1d' at T+1.
        
        # Let's shift the return column backwards by 1 day per symbol to get "Next Day Return"
        # Groups
        merged = merged.sort_values(by=['symbol', 'date'])
        merged['next_ret'] = merged.groupby('symbol')['close'].pct_change().shift(-1)
        
        # Note: pct_change() calculates (Curr-Prev)/Prev. 
        # shift(-1) moves T+1 value to T.
        # So at row T, 'next_ret' is (C[T+1]-C[T])/C[T]. This is correct for Buy Close T, Sell Close T+1.
        
        # Filter valid rows
        merged = merged.dropna(subset=['score', 'next_ret'])
        
        # Daily Loop or GroupBy
        # Group by Date
        daily_results = []
        
        dates = sorted(merged['date'].unique())
        
        capital = self.initial_capital
        
        for d in dates:
            day_data = merged[merged['date'] == d]
            
            # Select Top K
            if len(day_data) > self.top_k:
                top_picks = day_data.nlargest(self.top_k, 'score')
            else:
                top_picks = day_data
            
            if top_picks.empty:
                daily_results.append({
                    'date': d,
                    'portfolio_value': capital,
                    'daily_return': 0.0
                })
                continue
            
            # Equal weight computation
            # Avg return of the basket
            # Subtract transaction cost (Entry + Exit = 2 * cost?)
            # Simplified: cost applied to turnover. Daily turnover is 100% (since we rebalance daily).
            # So daily cost = 2 * transaction_cost (Buy + Sell).
            
            avg_ret = top_picks['next_ret'].mean()
            net_ret = avg_ret - (self.transaction_cost * 2)
            
            capital = capital * (1 + net_ret)
            
            daily_results.append({
                'date': d,
                'portfolio_value': capital,
                'daily_return': net_ret
            })
            
        results_df = pd.DataFrame(daily_results).set_index('date')
        return results_df
