# -*- coding: utf-8 -*-
"""
自动下载核心多变量时间序列数据集（HuggingFace Time-Series-Library 镜像 + UCI 北京多站点空气质量真实含缺失数据），
并同时生成：
1. datasets/raw_csv/ 下的标准宽表 CSV（供通用脚本及真实缺失分析使用）
2. code/DUET/dataset/forecasting/ 下的 TFB 标准三列长表 CSV (date, data, cols) 与 FORECAST_META.csv（供 DUET 直接开箱运行）
"""
import io
import os
import sys
import urllib.request
import zipfile
import pandas as pd

WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DIR = os.path.join(WORKSPACE, "datasets", "raw_csv")
TFB_DIR = os.path.join(WORKSPACE, "code", "DUET", "dataset", "forecasting")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(TFB_DIR, exist_ok=True)

HF_BASE = "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main"
DATASETS_TO_DOWNLOAD = {
    "ETTh1.csv": f"{HF_BASE}/ETT-small/ETTh1.csv",
    "ETTh2.csv": f"{HF_BASE}/ETT-small/ETTh2.csv",
    "ETTm1.csv": f"{HF_BASE}/ETT-small/ETTm1.csv",
    "ETTm2.csv": f"{HF_BASE}/ETT-small/ETTm2.csv",
    "Weather.csv": f"{HF_BASE}/weather/weather.csv",
    "Exchange.csv": f"{HF_BASE}/exchange_rate/exchange_rate.csv",
    "ILI.csv": f"{HF_BASE}/illness/national_illness.csv",
}

UCI_AQ_URL = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"


def download_file(url: str, dest: str):
    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        print(f"[Skip] Already exists: {os.path.basename(dest)} ({os.path.getsize(dest)/1024/1024:.2f} MB)")
        return
    print(f"[Download] {os.path.basename(dest)} <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        f.write(resp.read())
    print(f"[Done] {os.path.basename(dest)} ({os.path.getsize(dest)/1024/1024:.2f} MB)")


def wide_to_tfb_long(df_wide: pd.DataFrame, out_path: str):
    """
    将标准宽表 (第一列为 date, 其余列为各传感器通道) 转换为 TFB/DUET 标准三列长表 (date, data, cols)
    """
    cols = [c for c in df_wide.columns if c != "date"]
    dates = df_wide["date"].astype(str).values
    parts = []
    for col in cols:
        parts.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "data": pd.to_numeric(df_wide[col], errors="coerce").values,
                    "cols": col,
                }
            )
        )
    df_long = pd.concat(parts, axis=0, ignore_index=True)
    df_long.to_csv(out_path, index=False)


def prepare_standard_datasets():
    for filename, url in DATASETS_TO_DOWNLOAD.items():
        raw_path = os.path.join(RAW_DIR, filename)
        download_file(url, raw_path)
        tfb_path = os.path.join(TFB_DIR, filename)
        if not os.path.exists(tfb_path):
            print(f"[Convert -> TFB] {filename}")
            df = pd.read_csv(raw_path)
            if df.columns[0] != "date":
                df.rename(columns={df.columns[0]: "date"}, inplace=True)
            wide_to_tfb_long(df, tfb_path)


def prepare_beijing_air_quality():
    stations = {"Shunyi": "AQShunyi", "Wanliu": "AQWan"}
    if all(os.path.exists(os.path.join(RAW_DIR, f"{name}_with_real_NaN.csv"))
           for name in stations.values()):
        for name in stations.values():
            convert_air_quality(name)
        return
    zip_path = os.path.join(RAW_DIR, "beijing_air_quality_uci.zip")
    try:
        download_file(UCI_AQ_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            inner_zips = [n for n in zf.namelist() if n.endswith(".zip")]
            if inner_zips:
                inner_bytes = zf.read(inner_zips[0])
                inner_zf = zipfile.ZipFile(io.BytesIO(inner_bytes))
            else:
                inner_zf = zf

            num_cols = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
            for member in inner_zf.namelist():
                for key, out_prefix in stations.items():
                    if key in member and member.endswith(".csv"):
                        df = pd.read_csv(io.BytesIO(inner_zf.read(member)))
                        dates = pd.to_datetime(df[["year", "month", "day", "hour"]]).dt.strftime("%Y-%m-%d %H:%M:%S")
                        df_raw_missing = pd.concat([pd.Series(dates, name="date"), df[num_cols]], axis=1)
                        # 1) 保存保留真实 NaN 缺失的原始宽表（供真实受损观测实验直接读取掩码！）
                        raw_nan_path = os.path.join(RAW_DIR, f"{out_prefix}_with_real_NaN.csv")
                        if not os.path.exists(raw_nan_path):
                            df_raw_missing.to_csv(raw_nan_path, index=False)
                        missing_rate = df_raw_missing[num_cols].isna().mean().mean() * 100
                        print(f"[Real-Missing Saved] {out_prefix}_with_real_NaN.csv (真实总体缺失率: {missing_rate:.2f}%)")

                        convert_air_quality(out_prefix)
    except Exception as e:
        print(f"[Warn] UCI Air Quality download skipped or failed: {e}")


def convert_air_quality(name):
    """Build the legacy complete TFB export. Missing-data experiments use the raw CSV."""
    tfb_path = os.path.join(TFB_DIR, f"{name}.csv")
    if not os.path.exists(tfb_path):
        df = pd.read_csv(os.path.join(RAW_DIR, f"{name}_with_real_NaN.csv"))
        values = df.columns.drop("date")
        df[values] = df[values].interpolate(method="linear", limit_direction="both")
        wide_to_tfb_long(df, tfb_path)
        print(f"[Convert -> TFB] {name}.csv")


def build_forecast_meta():
    sys.path.insert(0, os.path.join(WORKSPACE, "code", "DUET"))
    from ts_benchmark.data.utils import load_series_info

    meta_rows = []
    for fname in sorted(os.listdir(TFB_DIR)):
        if fname.endswith(".csv") and fname != "FORECAST_META.csv":
            info = load_series_info(os.path.join(TFB_DIR, fname))
            info["size"] = "large"
            meta_rows.append(info)
            print(f"[Verified by DUET] {fname}: length={info['length']}, freq={info['freq']}, univariate={info['if_univariate']}")
    meta_df = pd.DataFrame(meta_rows)
    meta_path = os.path.join(TFB_DIR, "FORECAST_META.csv")
    meta_df.to_csv(meta_path, index=False)
    print(f"[Success] Generated {meta_path} with {len(meta_df)} datasets!")


if __name__ == "__main__":
    prepare_standard_datasets()
    prepare_beijing_air_quality()
    build_forecast_meta()
