
import pandas as pd
import numpy as np
import logging
from typing import Dict

logger = logging.getLogger(__name__)

class PerformanceMetrics:
    """Calculates performance metrics for backtest results."""
    
    @staticmethod
    def calculate(daily_returns: pd.Series) -> Dict[str, float]:
        """
        Args:
            daily_returns: Series of daily returns (percentage, e.g. 0.01 for 1%).
        Returns:
            Dict of metrics.
        """
        if daily_returns.empty:
            return {}
            
        total_ret = (1 + daily_returns).prod() - 1
        
        days = len(daily_returns)
        if days > 0:
            ann_ret = (1 + total_ret) ** (252 / days) - 1
        else:
            ann_ret = 0.0
            
        vol = daily_returns.std() * np.sqrt(252)
        
        sharpe = 0.0
        if vol > 0:
            sharpe = ann_ret / vol
            
        # Max Drawdown
        cum_ret = (1 + daily_returns).cumprod()
        peak = cum_ret.cummax()
        drawdown = (cum_ret - peak) / peak
        max_dd = drawdown.min()
        
        return {
            "Total Return": total_ret,
            "Annualized Return": ann_ret,
            "Volatility (Ann)": vol,
            "Sharpe Ratio": sharpe,
            "Max Drawdown": max_dd
        }
