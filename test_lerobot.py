import pandas as pd


path = '/home/rongping/openpi/lerobot_dataset/press_bottle/data/chunk-000/file-000.parquet'

try:
    df = pd.read_parquet(path)
    print("--- 数据概览 ---")
    print(df.info())
    print("\n--- 前 5 行数据 ---")
    print(df.head())
except Exception as e:
    print(f"读取失败，请检查路径。错误信息: {e}")