import pytest
import pandas as pd
import numpy as np
from trade_ranking.features.generator import FeatureGenerator

@pytest.fixture
def sample_config():
    return {
        "features": {
            "returns": [1],
            "ma": [2],
            "volatility_window": 2,
            "target_horizon": 1
        }
    }

@pytest.fixture
def sample_panel_config():
    return {
        "features": {
            "returns": [1],
            "relative_strength": [1], # Add relative strength for testing
            "ma": [2],
            "volatility_window": 2,
            "target_horizon": 1
        }
    }

@pytest.fixture
def sample_df():
    # Simple DF: price increases by 10 each day
    dates = pd.date_range("2023-01-01", periods=5)
    df = pd.DataFrame({
        "open": [100, 110, 120, 130, 140],
        "high": [105, 115, 125, 135, 145],
        "low": [95, 105, 115, 125, 135],
        "close": [100.0, 110.0, 120.0, 130.0, 140.0],
        "volume": [1000, 1000, 1000, 1000, 1000]
    }, index=dates)
    return df

def test_feature_generation(sample_config, sample_df):
    gen = FeatureGenerator(sample_config)
    processed = gen.generate_features(sample_df)
    
    # Check Return 1d: (110 - 100) / 100 = 0.1
    # First row is NaN
    assert np.isnan(processed['return_1d'].iloc[0])
    assert processed['return_1d'].iloc[1] == pytest.approx(0.1)
    
    # Check MA 2d: (100+110)/2 = 105
    assert processed['ma_2d'].iloc[1] == 105.0

def test_label_generation(sample_config, sample_df):
    gen = FeatureGenerator(sample_config)
    processed = gen.generate_labels(sample_df)
    
    # Target horizon 1
    # at t=0 (100), t+1 is 110. Return = 0.1
    assert processed['target_return'].iloc[0] == pytest.approx(0.1)
    
    # Last row should be NaN (no future data)
    assert np.isnan(processed['target_return'].iloc[-1])

def test_sector_features(sample_panel_config):
    dates = pd.date_range("2023-01-01", periods=5)
    
    # Create two sample dataframes for panel processing
    # df_a: price increases by 10 each day
    df_a = pd.DataFrame({
        "open": [100, 110, 120, 130, 140],
        "high": [105, 115, 125, 135, 145],
        "low": [95, 105, 115, 125, 135],
        "close": [100.0, 110.0, 120.0, 130.0, 140.0],
        "volume": [1000, 1000, 1000, 1000, 1000]
    }, index=dates)
    
    # df_b: price stays constant
    df_b = pd.DataFrame({
        "open": [100, 100, 100, 100, 100],
        "high": [100, 100, 100, 100, 100],
        "low": [100, 100, 100, 100, 100],
        "close": [100.0, 100.0, 100.0, 100.0, 100.0],
        "volume": [1000, 1000, 1000, 1000, 1000]
    }, index=dates)
    
    # Create panel DF
    df_a['symbol'] = 'A'
    df_b['symbol'] = 'B'
    df_panel = pd.concat([df_a, df_b])
    
    # Sector info: A and B are in the same sector "Tech"
    sector_info = pd.DataFrame({
        "symbol": ["A", "B"],
        "sector": ["Tech", "Tech"]
    })
    
    gen = FeatureGenerator(sample_panel_config)
    # Process panel
    processed = gen.process(df_panel, sector_info=sector_info)
    
    # Check A's relative strength at t=1 (second row of A)
    # Returns (1d):
    # A: t0->t1 (100->110) = 0.1
    # B: t0->t1 (100->100) = 0.0
    # Sector Avg Return at t1: (0.1 + 0.0) / 2 = 0.05
    # Relative Strength A at t1: 0.1 - 0.05 = 0.05
    
    # Filter for A at t1 (second row of A)
    row_a_t1 = processed[(processed['symbol'] == 'A') & (processed.index == dates[1])]
    
    assert not row_a_t1.empty
    val_rel = row_a_t1['rel_strength_1d'].iloc[0]
    assert val_rel == pytest.approx(0.05)
