
def test_sector_features(sample_config):
    df_config = sample_config.copy()
    df_config['features']['returns'] = [1]
    
    # 2 stocks, same sector, 2 days
    # Stock A: 100 -> 110 (10%)
    # Stock B: 100 -> 100 (0%)
    # Sector Avg: (10% + 0%) / 2 = 5%
    
    dates = pd.to_datetime(["2023-01-01", "2023-01-02"])
    
    # Data for Stock A
    df_a = pd.DataFrame({
        "symbol": ["A", "A"],
        "close": [100.0, 110.0],
        "open": [100, 110], "high": [110, 115], "low": [95, 105], "volume": [100, 100]
    }, index=dates)
    
    # Data for Stock B
    df_b = pd.DataFrame({
        "symbol": ["B", "B"],
        "close": [100.0, 100.0],
        "open": [100, 100], "high": [105, 105], "low": [95, 95], "volume": [100, 100]
    }, index=dates)
    
    # Combine (FeatureGenerator expects single DF usually for processing?? 
    # process() takes one DF. generate_sector_features takes one DF (merged panel?).
    # Wait, process() logic is: iterate raw files, process individually, THEN combine?
    # NO. Pipeline combines THEN saves.
    # Actually, pipeline iterates raw files (individual stocks), calls process() on EACH.
    # BUT generate_sector_features needs PANEL data (or at least knowledge of other stocks in sector) to compute average.
    # My implementation:
    # `sector_avg = df.groupby(['date', 'sector'])[col].transform('mean')`
    # If df only contains ONE stock (which pipeline does currently), the "sector average" is just THAT stock's return!
    # THIS IS A BUG in my logic/pipeline flow.
    
    # Correction:
    # To compute sector average, we need Cross-Sectional data (Panel).
    # But pipeline processes stock by stock to avoid loading everything into memory (if possible), or maybe it loads everything?
    # In `run_features`:
    # `all_data.append(df_feat)` -> Then `full_df = pd.concat(all_data)`
    # The `process` call happens inside the loop: `df_feat = feat_gen.process(df_raw, sector_info=sector_info)`
    # So `df_raw` is ONE stock.
    # Groupby(['date', 'sector']) on ONE stock will result in mean = stock's value.
    # Relative strength will be 0.
    
    # I need to refactor `run_features` to:
    # 1. Load ALL raw data.
    # 2. Combine into one Panel.
    # 3. Pass Panel to FeatureGenerator.
    
    pass
