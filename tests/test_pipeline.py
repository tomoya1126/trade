import pytest
import os
import shutil
import pandas as pd
from trade_ranking.data.loader import get_data_loader
from trade_ranking.models.ranker import Ranker

@pytest.fixture
def temp_config(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    return {
        "project": {
            "data_dir": str(data_dir),
            "raw_data_subdir": "raw",
            "processed_data_subdir": "processed",
            "models_dir": str(tmp_path / "models")
        },
        "moomoo": {},
        "model": {
             "params": {"objective": "regression", "metric": "l2"} # regression for speed/simplicity
        }
    }

def test_mock_loader(temp_config):
    loader = get_data_loader(temp_config) # mode is mock by default
    res = loader.fetch_ohlcv(["TEST"], "2023-01-01")
    assert isinstance(res, dict)
    assert "TEST" in res
    assert not res["TEST"].empty
    assert 'close' in res["TEST"].columns

def test_ranker_logic(temp_config):
    # Setup dummy data
    df = pd.DataFrame({
        "date": pd.to_datetime(["2023-01-01", "2023-01-01", "2023-01-02", "2023-01-02"]),
        "symbol": ["A", "B", "A", "B"],
        "f1": [1.0, 2.0, 1.0, 2.0],
        "target": [0.1, 0.2, 0.3, 0.4]
    }).sort_values('date')
    
    ranker = Ranker(temp_config)
    X, y, groups = ranker.prepare_data(df, ["f1"], "target")
    
    # Groups should be [2, 2] because 2 items per date
    assert len(groups) == 2
    assert groups[0] == 2
    assert groups[1] == 2
    assert len(X) == 4
