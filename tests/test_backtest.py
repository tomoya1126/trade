
import pytest
import pandas as pd
import numpy as np
from trade_ranking.backtest.engine import BacktestEngine
from trade_ranking.backtest.metrics import PerformanceMetrics

@pytest.fixture
def mock_market_data():
    dates = pd.date_range("2023-01-01", periods=10, freq='B')
    # 2 stocks
    # Stock A: Constant growth 1% per day
    # Stock B: Flat 0%
    
    data = []
    price_a = 100
    price_b = 100
    
    for d in dates:
        data.append({"date": d, "symbol": "A", "close": price_a})
        data.append({"date": d, "symbol": "B", "close": price_b})
        price_a *= 1.01
        
    return pd.DataFrame(data)

@pytest.fixture
def mock_scores(mock_market_data):
    # Score A higher than B always
    scores = mock_market_data[['date', 'symbol']].copy()
    scores['score'] = np.where(scores['symbol'] == 'A', 1.0, 0.5)
    return scores

def test_backtest_engine(mock_market_data, mock_scores):
    config = {
        "backtest": {
            "top_k": 1,
            "transaction_cost": 0.0, # Zero cost for easy check
            "initial_capital": 1000.0
        }
    }
    
    engine = BacktestEngine(config)
    results = engine.run(mock_market_data, mock_scores)
    
    assert not results.empty
    # We expect positive return because we picked A (which grows 1% daily)
    # Note: run() uses Next Day Return.
    # T=0, Score A=1. Pick A.
    # T=0 Next Return = (P_A[1]-P_A[0])/P_A[0] = 0.01
    
    first_day_ret = results['daily_return'].iloc[0]
    assert first_day_ret == pytest.approx(0.01)
    
    final_val = results['portfolio_value'].iloc[-1]
    assert final_val > 1000.0

def test_metrics():
    # +1% every day for 252 days
    returns = pd.Series([0.01] * 252)
    metrics = PerformanceMetrics.calculate(returns)
    
    assert metrics['Total Return'] > 0
    assert metrics['Sharpe Ratio'] > 0 # Vol is 0, handled?
    
    # Check div by zero protection in sharpe?
    # Actually my implementation does vol > 0 check.
    # If constant return, vol=0. Sharpe = 0 in my code.
    # Ideally Sharpe is infinite, but 0 is safe.
    assert metrics['Volatility (Ann)'] == 0.0
    assert metrics['Sharpe Ratio'] == 0.0 
