# Meridian MMM Analysis Platform 📊

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Latest-FF4B4B.svg)](https://streamlit.io/)
[![Google Meridian](https://img.shields.io/badge/Google_Meridian-Latest-green.svg)](https://developers.google.com/meridian)

## 📌 概要 (Overview)
本アプリケーションは、Googleが開発した最新の次世代ベイズ統計モデリングライブラリ「**Meridian**」を活用し、マーケティング投資の最適化（ROI最大化）を行うためのStreamlitベースのWEBダッシュボードです。

データアナリストやメディアプランナーが、過去のプロモーション実績から各施策の「真の貢献度（インクリメンタリティ）」や「メディア固有の特性」を可視化し、次期の最適な予算アロケーション（配分）をシミュレーションするための強力な意思決定サポートツールとして設計されています。

## ✨ 主な機能 (Key Features)

1. **探索的データ分析 (EDA)**
   - アップロードされたCSVデータの欠損値チェック機能
   - 各変数間の相関関係を可視化するヒートマップ（Seabornによる描画）
2. **次世代ベイズ推定によるモデリング (Bayesian MCMC Modeling)**
   - PyTensorをバックエンドとした高速なマルコフ連鎖モンテカルロ法（MCMC）による事後分布のサンプリング
   - ブラウザのUI上からMCMCパラメータ（`n_chains`, `n_adapt`, `n_burnin`, `n_keep`）を柔軟に調整可能
3. **インサイト抽出レポート (Business Dashboards)**
   - **モデル診断:** R-hatによる収束診断、予測精度（R², MAPE）、事前/事後分布の比較
   - **パフォーマンス評価:** 貢献度（Waterfall/Pie Chart）、ROI、獲得単価（CPIK）の可視化
   - **トレンド分析:** メディア別影響力の時系列推移（Area Chart）と順位変動（Bump Chart）
   - **メディア特性:** 残存効果（Adstock Decay）および 飽和効果・収穫逓減（Hill Curves）の特定
4. **最適予算配分シミュレーション (Budget Optimization)**
   - 過去と同じ総予算枠の条件下で、目的変数（KPI）を最大化する理想的な予算配分を自動計算
   - 最適化前後のアロケーション比較と、最適化による費用・KPIの純増予測（Delta）の可視化
   - グラフ画像をワンクリックで推奨ファイル名にてPNGダウンロード可能

## 🛠 技術スタック (Tech Stack)
- **Frontend / Backend**: Streamlit
- **MMM Engine**: Google Meridian
- **Computation**: PyTensor, ArviZ
- **Data Manipulation**: Pandas, NumPy
- **Visualization**: Altair (Vega-Lite), Matplotlib, Seaborn
- **Image Processing**: vl-convert-python (AltairグラフのPNGエクスポート用)

## 🚀 デプロイと環境構築の注意点 (Deployment Notes)
本アプリケーションは、Google Meridianの仕様に準拠するため **Python 3.11** 環境が必須となります。
ローカルまたはクラウド環境（Streamlit Community Cloud等）で構築する際は、以下の `requirements.txt` の構成を維持してください。特にグラフのダウンロード機能には `vl-convert-python` が必要です。
```text
streamlit
pandas
numpy
scipy
matplotlib
seaborn
japanize-matplotlib
google-meridian
vl-convert-python
altair