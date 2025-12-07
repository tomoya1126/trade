from dataclasses import dataclass
from typing import List, Optional
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod

@dataclass
class NewsItem:
    symbol: str
    published_at: pd.Timestamp
    source: str
    headline: str
    body: Optional[str] = None
    language: str = "en"

class BaseNewsFeatureExtractor(ABC):
    @abstractmethod
    def extract_features(self, symbol: str, date: pd.Timestamp, window_days: int = 5) -> np.ndarray:
        """
        Extracts news features for a given symbol and date.
        Returns a numpy array of features.
        """
        pass

class StubNewsFeatureExtractor(BaseNewsFeatureExtractor):
    def __init__(self, output_dim: int = 10):
        self.output_dim = output_dim

    def extract_features(self, symbol: str, date: pd.Timestamp, window_days: int = 5) -> np.ndarray:
        # Return a zero vector of specified dimension
        return np.zeros(self.output_dim)

    def process_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Mock batch processing ensuring interface compatibility.
        Adds dummy columns 'news_0', 'news_1', ...
        """
        if df.empty:
            return df
        
        # Determine unique dates/symbols if needed, or just append zeros locally
        # For efficiency in pandas, we just assign zero columns
        news_cols = pd.DataFrame(
            0.0, 
            index=df.index, 
            columns=[f'news_{i}' for i in range(self.output_dim)]
        )
        return pd.concat([df, news_cols], axis=1)
