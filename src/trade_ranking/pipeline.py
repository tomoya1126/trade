import argparse
import yaml
import logging
import os
import pandas as pd
from typing import Dict, List

from trade_ranking.data.loader import get_data_loader
from trade_ranking.features.generator import FeatureGenerator
from trade_ranking.features.news import StubNewsFeatureExtractor
from trade_ranking.models.ranker import Ranker

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_config(path: str = "config.yaml") -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def run_fetch_data(config: Dict, args):
    logger.info("Starting Data Fetch...")
    
    # Override mode if flag present, else use config
    if args.mock:
        config['project']['mode'] = 'mock'
    
    loader = get_data_loader(config)
    
    # Fetch Universe
    universe_df = loader.fetch_universe()
    if universe_df.empty:
        logger.warning("Universe is empty.")
        return
        
    logger.info(f"Universe size: {len(universe_df)}")
    
    # Handle symbol list (mock returns 'code' column, real returns 'code')
    if 'code' in universe_df.columns:
        symbols = universe_df['code'].tolist()
    else:
        logger.warning("Universe DF missing 'code' column. Using index?")
        symbols = universe_df.index.tolist()

    # Determine date range
    start_date = config['project'].get('start_date', '2018-01-01')
    if args.start_date:
        start_date = args.start_date
        
    # Incremental logic: Check if we have data, then update from last date
    # Phase 1 requirement: "Existing raw data... incremental update"
    
    # We will split symbols into "fresh" and "update" if we want to be super efficient,
    # but for now, let's just ask loader to fetch.
    # Ideally, loader's fetch_ohlcv or a higher level loop handles this.
    
    # Simple logic: Loop symbols, check last date, fetch diff
    batch_size = 50 # Process in batches to avoid huge memory/request
    
    for i in range(0, len(symbols), batch_size):
        batch = symbols[i:i+batch_size]
        logger.info(f"Processing batch {i} to {i+len(batch)}: {batch[:3]}...")
        
        # NOTE: For true optimization, we should check each symbol's last date.
        # But MoomooDataLoader batching usually implies same time range.
        # We will iterate one by one in this logic or trust loader to handle list.
        # My Loader generic interface takes a list. Let's try passing the list.
        # However, to do incremental per symbol, we might need a separate loop.
        
        # Let's iterate individually to be safe and handle incremental per symbol
        for symbol in batch:
            last_date = loader.get_latest_date(symbol)
            fetch_start = start_date
            
            if last_date:
                # Next day
                last_dt = pd.to_datetime(last_date)
                fetch_start = (last_dt + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
                if pd.to_datetime(fetch_start) > pd.to_datetime('today'):
                    continue # Up to date
            
            logger.info(f"Fetching {symbol} from {fetch_start}...")
            # returns dict {sym: df}
            results = loader.fetch_ohlcv([symbol], start_date=fetch_start) 
            
            if symbol in results and not results[symbol].empty:
                loader.save_raw(symbol, results[symbol])
            
    logger.info("Data Fetch Completed.")

def run_features(config: Dict, args):
    logger.info("Starting Feature Generation...")
    loader = get_data_loader(config) # Local mode implicitly
    processed_dir = loader.processed_dir
    raw_dir = loader.raw_dir
    
    # Initialize generators
    feat_gen = FeatureGenerator(config)
    news_gen = StubNewsFeatureExtractor()
    
    if not os.path.exists(raw_dir):
        logger.error(f"Raw directory not found: {raw_dir}")
        return

    # Fetch Sector Info (Task B)
    # We need a list of all symbols present in raw_dir to fetch their sectors
    raw_files = [f for f in os.listdir(raw_dir) if f.endswith(".csv")]
    all_symbols = [f.replace(".csv", "") for f in raw_files]
    
    sector_info = pd.DataFrame()
    if all_symbols:
        logger.info("Fetching sector info...")
        sector_info = loader.fetch_sector_info(all_symbols)
        logger.info(f"Sector info fetched for {len(sector_info)} symbols.")

    all_data = []

    all_raw_data = []
    
    for filename in raw_files:
        symbol = filename.replace(".csv", "")
        df_raw = loader.load_raw(symbol)
        
        if df_raw.empty: continue
        
        # Add symbol column immediately
        df_raw['symbol'] = symbol
        # Ensure date is available
        if 'date' not in df_raw.columns:
            df_raw['date'] = df_raw.index
            
        all_raw_data.append(df_raw)
        
    if not all_raw_data:
        logger.warning("No data found to process.")
        return

    # Combine into single panel BEFORE feature generation
    # This enables sector averages and relative strength
    logger.info(f"Combining raw data for {len(all_raw_data)} symbols...")
    full_df = pd.concat(all_raw_data).sort_values(by=['date', 'symbol'])
    
    # Process Panel
    logger.info("Generating features on panel data...")
    full_df = feat_gen.process(full_df, sector_info=sector_info)
    
    # News Stub
    full_df = news_gen.process_all(full_df)
    
    # Save
    out_path = os.path.join(processed_dir, "dataset.parquet")
    full_df.to_parquet(out_path)
    logger.info(f"Features saved to {out_path}, shape: {full_df.shape}")

def run_train(config: Dict, args):
    logger.info("Starting Training...")
    loader = get_data_loader(config)
    dataset_path = os.path.join(loader.processed_dir, "dataset.parquet")
    
    if not os.path.exists(dataset_path):
        logger.error(f"Dataset not found: {dataset_path}")
        return

    df = pd.read_parquet(dataset_path)
    
    # Simple Time Split
    dates = df['date'].unique()
    dates = sorted(dates) # Fix for AttributeError: 'sort'
    if len(dates) < 2:
        logger.error("Not enough dates to split.")
        return
        
    split_idx = int(len(dates) * 0.8)
    split_date = dates[split_idx]
    
    train_df = df[df['date'] <= split_date]
    valid_df = df[df['date'] > split_date]
    
    logger.info(f"Train period: {train_df['date'].min()} to {train_df['date'].max()} ({len(train_df)} rows)")
    logger.info(f"Valid period: {valid_df['date'].min()} to {valid_df['date'].max()} ({len(valid_df)} rows)")
    
    excludes = ['date', 'symbol', 'target_return']
    # Also exclude news columns if they are not numeric or just stubs? They are numeric stubs.
    feature_cols = [c for c in df.columns if c not in excludes]
    # Filter non-numeric just in case (e.g. if we left string cols)
    feature_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]

    label_col = 'target_return'
    
    ranker = Ranker(config)
    ranker.train(train_df, feature_cols, label_col, valid_df)
    
    model_path = os.path.join(config['project']['models_dir'], "lgbm_model.txt")
    ranker.save(model_path)
    logger.info(f"Model saved to {model_path}")

def run_rank(config: Dict, args):
    logger.info("Generating Daily Ranking...")
    # Load model
    model_path = os.path.join(config['project']['models_dir'], "lgbm_model.txt")
    ranker = Ranker(config)
    try:
        ranker.load(model_path)
    except Exception as e:
        logger.error(str(e))
        return

    loader = get_data_loader(config)
    dataset_path = os.path.join(loader.processed_dir, "dataset.parquet")
    df = pd.read_parquet(dataset_path)
    
    last_date = df['date'].max()
    target_date = args.date if args.date else str(last_date.date())
    logger.info(f"Ranking for date: {target_date}")
    
    current_df = df[df['date'].astype(str) == target_date].copy()
    
    if current_df.empty:
        logger.error(f"No data found for {target_date}")
        return

    excludes = ['date', 'symbol', 'target_return']
    feature_cols = [c for c in df.columns if c not in excludes]
    feature_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]

    scores = ranker.predict(current_df, feature_cols)
    current_df['score'] = scores
    
    # Sort
    ranking = current_df[['date', 'symbol', 'score']].sort_values(by='score', ascending=False)
    
    out_dir = config['project']['outputs_dir']
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, f"ranking_{target_date}.csv")
    ranking.to_csv(out_file, index=False)
    
    logger.info(f"Ranking saved to {out_file}")
    print(ranking.head(10))

def run_backtest(config: Dict, args):
    logger.info("Starting Backtest...")
    from trade_ranking.backtest.engine import BacktestEngine
    from trade_ranking.backtest.metrics import PerformanceMetrics
    
    # Load Model
    model_path = os.path.join(config['project']['models_dir'], "lgbm_model.txt")
    ranker = Ranker(config)
    try:
        ranker.load(model_path)
    except Exception as e:
        logger.error(str(e))
        return

    # Load Data
    loader = get_data_loader(config)
    dataset_path = os.path.join(loader.processed_dir, "dataset.parquet")
    df = pd.read_parquet(dataset_path)
    
    # Use Validation/Test period for backtest
    # For simplicity, we use the same split limit as train
    dates = sorted(df['date'].unique())
    dates = sorted(df['date'].unique())
    split_idx = int(len(dates) * 0.8)
    split_date = dates[split_idx]
    
    valid_df = df[df['date'] > split_date].copy()
    if valid_df.empty:
        logger.error("No validation data found for backtest.")
        return
        
    logger.info(f"Backtesting on period: {valid_df['date'].min()} to {valid_df['date'].max()}")
    
    # Predict Scores
    excludes = ['date', 'symbol', 'target_return', 'score']
    feature_cols = [c for c in df.columns if c not in excludes and pd.api.types.is_numeric_dtype(df[c])]
    
    scores_series = ranker.predict(valid_df, feature_cols)
    valid_df['score'] = scores_series
    
    # Create explicit scores DataFrame
    scores_df = valid_df[['date', 'symbol', 'score']].copy()
    
    # Run Backtest
    engine = BacktestEngine(config)
    
    # We need 'close' in valid_df for return calculation. 
    results = engine.run(valid_df, scores_df)
    
    if results.empty:
        logger.warning("Backtest produced no results.")
        return
        
    # Metrics
    metrics = PerformanceMetrics.calculate(results['daily_return'])
    
    print("\n=== Backtest Performance ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    print("============================")
    
    # Save results
    out_dir = config['project']['outputs_dir']
    os.makedirs(out_dir, exist_ok=True)
    res_file = os.path.join(out_dir, "backtest_results.csv")
    results.to_csv(res_file)
    logger.info(f"Backtest results saved to {res_file}")

def main():
    parser = argparse.ArgumentParser(description="Trade Ranking Pipeline")
    subparsers = parser.add_subparsers(dest="mode", required=True)
    
    # Fetch Data
    p_fetch = subparsers.add_parser("fetch_data")
    p_fetch.add_argument("--start_date", default=None)
    p_fetch.add_argument("--mock", action="store_true", help="Force mock data")

    # Features
    p_feat = subparsers.add_parser("features")

    # Train
    p_train = subparsers.add_parser("train")

    # Rank
    p_rank = subparsers.add_parser("rank")
    p_rank.add_argument("--date", help="YYYY-MM-DD", default=None)

    # Backtest
    p_backtest = subparsers.add_parser("backtest")

    args = parser.parse_args()
    config = load_config()

    if args.mode == "fetch_data":
        run_fetch_data(config, args)
    elif args.mode == "features":
        run_features(config, args)
    elif args.mode == "train":
        run_train(config, args)
    elif args.mode == "rank":
        run_rank(config, args)
    elif args.mode == "backtest":
        run_backtest(config, args)

if __name__ == "__main__":
    main()
