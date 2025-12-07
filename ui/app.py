
import streamlit as st
import os
import sys
import yaml
from typing import List

# Ensure src is in path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from trade_ranking.utils.runner import run_command, format_output

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.yaml")

def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main():
    st.set_page_config(page_title="Trade Ranking Pipeline", layout="wide")
    st.title("Trade Ranking Pipeline Manager")

    config = load_config()

    # Sidebar for Config Display
    with st.sidebar:
        st.header("Current Config")
        st.code(yaml.dump(config, default_flow_style=False), language="yaml")
        
    tab1, tab2 = st.tabs(["Pipeline Operations", "Tests & Status"])

    with tab1:
        st.header("Pipeline Operations")
        
        # User Inputs
        col1, col2 = st.columns(2)
        with col1:
            mode = st.radio("Mode", ["mock", "real"], index=0 if config['project']['mode'] == 'mock' else 1)
        with col2:
            start_date = st.date_input("Start Date (for fetch)", value=None)

        st.markdown("---")
        
        # Actions
        # We assume running python -m trade_ranking.pipeline ...
        # We need to pass cwd
        cwd = os.path.join(os.path.dirname(__file__), "..")
        env_python = sys.executable

        # Fetch Data
        st.subheader("1. Data Fetching")
        if st.button("Fetch Data"):
            cmd = [env_python, "-m", "trade_ranking.pipeline", "fetch_data"]
            if mode == "mock":
                cmd.append("--mock")
            if start_date:
                cmd.extend(["--start_date", str(start_date)])
            
            with st.spinner("Fetching data..."):
                code, out, err = run_command(cmd, cwd=cwd)
                st.text_area("Fetch Output", value=format_output(code, out, err), height=300)
                if code == 0:
                    st.success("Data fetch completed!")
                else:
                    st.error("Data fetch failed.")
        
        # Features
        st.subheader("2. Feature Engineering")
        if st.button("Generate Features"):
            cmd = [env_python, "-m", "trade_ranking.pipeline", "features"]
            with st.spinner("Generating features..."):
                code, out, err = run_command(cmd, cwd=cwd)
                st.text_area("Features Output", value=format_output(code, out, err), height=300)
        
        # Train
        st.subheader("3. Model Training")
        if st.button("Train Model"):
            cmd = [env_python, "-m", "trade_ranking.pipeline", "train"]
            with st.spinner("Training model..."):
                code, out, err = run_command(cmd, cwd=cwd)
                st.text_area("Train Output", value=format_output(code, out, err), height=300)

        # Rank
        st.subheader("4. Daily Ranking")
        rank_date = st.date_input("Ranking Date", value=None)
        if st.button("Generate Ranking"):
            cmd = [env_python, "-m", "trade_ranking.pipeline", "rank"]
            if rank_date:
                cmd.extend(["--date", str(rank_date)])
            with st.spinner("Ranking..."):
                code, out, err = run_command(cmd, cwd=cwd)
                st.text_area("Rank Output", value=format_output(code, out, err), height=300)

        # Backtest
        st.subheader("5. Backtest")
        if st.button("Run Backtest"):
            cmd = [env_python, "-m", "trade_ranking.pipeline", "backtest"]
            with st.spinner("Backtesting..."):
                code, out, err = run_command(cmd, cwd=cwd)
                st.text_area("Backtest Output", value=format_output(code, out, err), height=300)

    with tab2:
        st.header("Tests & System Status")
        
        if st.button("Run Unit Tests (pytest)"):
            cwd = os.path.join(os.path.dirname(__file__), "..")
            cmd = [env_python, "-m", "pytest", "tests"]
            with st.spinner("Running tests..."):
                code, out, err = run_command(cmd, cwd=cwd)
                st.text_area("Test Output", value=format_output(code, out, err), height=500)
                if code == 0:
                    st.success("All tests passed!")
                else:
                    st.error("Tests failed.")

if __name__ == "__main__":
    main()
