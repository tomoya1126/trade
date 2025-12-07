import lightgbm as lgb
import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Optional
import pickle
import os

logger = logging.getLogger(__name__)

class Ranker:
    def __init__(self, config: Dict):
        self.config = config
        self.model_config = config.get("model", {})
        self.params = self.model_config.get("params", {
            "objective": "lambdarank",
            "metric": "ndcg",
            "verbosity": -1
        })
        self.model = None

    def prepare_data(self, df: pd.DataFrame, feature_cols: List[str], label_col: str):
        """Prepares data for LightGBM Ranker (with groups)."""
        # Ensure data is sorted by date (group ID)
        df = df.sort_values(by="date")
        
        # Group by date to count items per group
        # Note: We assume the index is NOT the date, or if it is, we reset it.
        # Ideally, we should have a 'date' column.
        if 'date' not in df.columns:
            # If indices are datetime, reset index
            if isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index().rename(columns={'index': 'date'})
            else:
                raise ValueError("DataFrame must have a 'date' column or DatetimeIndex for ranking groups.")
                
        # Drop rows with NaN in features or label
        train_df = df.dropna(subset=feature_cols + [label_col])
        
        X = train_df[feature_cols]
        y = train_df[label_col]
        
        # Create queries (groups). Each date is a query.
        # LightGBM requires all items in a query to be consecutive.
        group_counts = train_df.groupby('date').size().sort_index()
        # Ensure X and y are sorted by date exactly matching group_counts order
        # (groupby size sorts by key, so we're good if we sorted df by date)
        
        # Verify sorting matches
        # The dataframe is already sorted by date above.
        
        return X, y, group_counts.values

    def train(self, df: pd.DataFrame, feature_cols: List[str], label_col: str, valid_df: Optional[pd.DataFrame] = None):
        """Trains the ranking model."""
        logger.info("Preparing training data...")
        X_train, y_train, q_train = self.prepare_data(df, feature_cols, label_col)
        
        train_set = lgb.Dataset(X_train, label=y_train, group=q_train)
        valid_sets = [train_set]
        valid_names = ['train']
        
        if valid_df is not None:
            logger.info("Preparing validation data...")
            X_val, y_val, q_val = self.prepare_data(valid_df, feature_cols, label_col)
            val_set = lgb.Dataset(X_val, label=y_val, group=q_val, reference=train_set)
            valid_sets.append(val_set)
            valid_names.append('valid')
            
        logger.info(f"Starting training with params: {self.params}")
        self.model = lgb.train(
            self.params,
            train_set,
            num_boost_round=self.model_config.get("params", {}).get("n_estimators", 100),
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=[lgb.log_evaluation(10)]
        )
        logger.info("Training completed.")

    def predict(self, df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
        
        # Prepare X
        if 'date' not in df.columns and isinstance(df.index, pd.DatetimeIndex):
             # Just for feature extraction if needed, though predict usually just takes X
             pass
        
        X = df[feature_cols]
        return self.model.predict(X)

    def save(self, path: str):
        if self.model is None:
            raise ValueError("No model to save.")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save_model(path)
        
    def load(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        self.model = lgb.Booster(model_file=path)
        logger.info(f"Model loaded from {path}")
