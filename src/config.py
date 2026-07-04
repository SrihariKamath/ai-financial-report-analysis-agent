"""Application configuration for the financial report analysis agent."""

from pathlib import Path
import os

from dotenv import load_dotenv


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORTS_PATH = DATA_DIR / "sample_financial_reports.csv"
STOCK_METRICS_PATH = DATA_DIR / "sample_stock_metrics.csv"

MODEL_NAME = os.getenv("MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
TOP_K = int(os.getenv("TOP_K", "3"))
