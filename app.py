import os
# 計算エンジンのコンパイルエラーをOSレベルで回避
os.environ["NUMBA_DISABLE_JIT"] = "1"  
os.environ["PYTENSOR_FLAGS"] = "cxx="

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import japanize_matplotlib # グラフの日本語化
import datetime
import io

# --- Meridian Imports ---
from meridian.data import data_frame_input_data_builder
from meridian.model import model as meridian_model
from meridian.analysis import visualizer
from meridian.analysis import optimizer

# --- ユーティリティ関数 ---
def display_manual_image(path, caption):
    col1, col2, col3 = st.columns([1, 6, 1])
    with col2:
        if os.path.exists(path):
            st.image(path, caption=f"【表示例】{caption}", use_container_width=True)
        else:
            st.info(f"💡 **画像プレースホルダー: {caption}**\n\n分析結果からダウンロードした画像を `{path}` という名前で保存すると、ここに自動表示されます。")

def st_altair_with_download(chart, filename, button_text="画像をダウンロード"):
    """Altairチャートを表示し、UIを改善したダウンロードボタンを付与する関数"""
    with st.container(border=True): # グラフとボタンを1つの枠（カード）にまとめる
        st.altair_chart(chart, use_container_width=True)
        
        st.divider() # グラフとダウンロードエリアの区切り線
        
        try:
            # AltairチャートをPNGバイナリに変換
            png_data = chart.to_png(format="png")
            col_text, col_btn = st.columns([3, 2]) # 左右の幅のバランスを調整
            with col_text:
                st.caption(f"💾 保存ファイル名: `{filename}`")
            with col_btn:
                st.download_button(
                    label=f"📥 {button_text}",
                    data=png_data,
                    file_name=filename,
                    mime="image/png",
                    key=filename, # ボタンの重複エラーを防ぐための一意のキー
                    use_container_width=True, # ボタンを横幅いっぱいに広げる
                    type="primary" # 目立つアクセントカラーに変更
                )
        except ImportError:
            st.caption(f"💡 ボタンで直接ダウンロードするには、ターミナルで `pip install vl-convert-python` を実行し、アプリを再起動してください。現状は右上の「･･･」メニューから手動で保存してください。")
        except Exception:
            st.caption(f"💡 グラフ右上の「･･･」メニューから保存し、手動で `{filename}` にリネームしてください。")

# --- ページ設定 ---
st.set_page_config(page_title="Meridian MMM 分析プラットフォーム", layout="wide")

st.sidebar.title("操作メニュー")
page = st.sidebar.radio("移動先を選択してください", ["📊 分析ダッシュボード", "📘 操作マニュアル"])

# =====================================================================
# ページA：マニュアル
# =====================================================================
if page == "📘 操作マニュアル":
    st.title("📘 Meridian MMM 分析プラットフォーム：活用ガイドとインサイト解釈")
    st.info("""
    **【Executive Summary】**
    本ダッシュボードは、Googleのベイズ統計モデリングエンジン「Meridian」を活用し、マーケティング投資のROI最大化を支援する分析プラットフォームです。
    本ページでは、出力される全ダッシュボードのグラフと完全に1対1で対応する形で、「分析の目的」「解釈基準」「アクションへの接続」を解説します。
    """)

    st.markdown("---")
    st.header("🔍 【タブ1】モデル診断（Model Diagnostics）")
    st.write("AI（MCMCサンプリング）の推論結果が統計的に信頼できる状態であるか、モデルの妥当性を検証します。")

    st.subheader("① 収束診断")
    display_manual_image("images/rhat_boxplot.png", "収束診断（R-hat）")
    st.write("**【分析の目的】** ベイズ推論が安定した解（事後分布）に到達したかを確認します。")
    st.write("**【解釈の基準】** 各パラメータのR-hat値が **1.1以下** に収束していることが必須条件です。")

    st.subheader("② 予測精度")
    display_manual_image("images/predictive_accuracy.png", "予測精度 (Predictive Accuracy)")
    st.write("**【分析の目的】** 構築したモデルが過去のKPI推移をどの程度説明できているか（R² や MAPE 等）を定量評価します。")
    st.write("**【解釈の基準】** R²が0.99など過度に高い場合は「過学習」のリスクがあります。実務上は0.7〜0.9程度が健全な目安です。")

    st.subheader("③ 事前分布と事後分布の比較")
    display_manual_image("images/prior_posterior.png", "事前分布と事後分布の比較")
    st.write("**【分析の目的】** モデリング前の「仮説（事前分布）」から、データを与えて学習させた後の「結論（事後分布）」がどう変化したかを評価します。")
    st.write("**【解釈の基準】** 2つの分布がズレていれば「データから新しいインサイトを得た」、重なっていれば「事前仮説を強固に裏付けた」と解釈します。")

    st.markdown("---")
    st.header("📊 【タブ2】結果・メディア評価（Results & Media Evaluation）")
    st.write("過去の実績において、各施策が目的変数（KPI）に与えた「純増効果」と「固有特性」を評価します。")

    st.subheader("④ モデルの当てはまり（Model Fit）")
    display_manual_image("images/model_fit.png", "モデルの当てはまり")
    st.write("**【分析の目的】** 実際のKPI実績（黒線）とAIの予測値（色線）の推移を視覚的に比較し、季節性やトレンドの捉え方を確認します。")

    st.subheader("⑤ メディア貢献度の内訳（ウォーターフォール）")
    display_manual_image("images/waterfall.png", "メディア貢献度の内訳")
    st.write("**【分析の目的】** 獲得した全KPIを「ベースライン」と「各施策の純増貢献分」に絶対数で分解し、ビジネスインパクトの構造を可視化します。")

    st.subheader("⑥ メディア貢献度の割合（ドーナツ型）")
    display_manual_image("images/pie_chart.png", "メディア貢献度の割合")
    st.write("**【分析の目的】** 各メディアの貢献度を全体に対するパーセンテージ（シェア）で把握し、ポートフォリオのバランスを評価します。")

    st.subheader("⑦ ROI（投資対効果）")
    display_manual_image("images/roi.png", "ROI（投資対効果）")
    st.write("**【分析の目的】** 1単位の投資から得られたKPIリターンを可視化し、各施策の「収益性」を評価します。")

    st.subheader("⑧ 獲得単価（CPIK: Cost Per Incremental KPI）")
    display_manual_image("images/cpik.png", "獲得単価（CPIK）")
    st.write("**【分析の目的】** 1単位の純増KPIを獲得するために要したコストを示します。棒が低いほど効率良く獲得できていることを意味します。")

    st.subheader("⑨ メディア別貢献度の時系列推移と順位変動")
    display_manual_image("images/area_chart.png", "時系列推移 (Area Chart)")
    display_manual_image("images/bump_chart.png", "順位変動 (Bump Chart)")
    st.write("**【分析の目的】** 季節ごとの各メディアの影響力推移（Area）と、主役となるメディアの順位入れ替わり（Bump）を追跡し、出稿計画に活かします。")

    st.subheader("⑩ 残存効果（Adstock Decay）")
    display_manual_image("images/adstock.png", "残存効果")
    st.write("**【分析の目的】** 広告出稿後、効果が時間経過とともにどう減衰するかを評価します。")

    st.subheader("⑪ 飽和効果・収穫逓減（Hill Curves）")
    display_manual_image("images/hill_curves.png", "飽和効果・収穫逓減")
    st.write("**【分析の目的】** 投資額と獲得KPIの非線形な関係を評価します。曲線が平坦化したメディアへの追加投資は限界効用が低下しています。")

    st.markdown("---")
    st.header("💰 【タブ3】予算最適化（Budget Optimization）")
    st.write("モデルのインサイトを統合し、総予算を維持したままKPIを最大化する理想的な予算配分をシミュレーションします。")

    st.subheader("⑫ 最適化前後の予算配分比較（過去の実績）")
    display_manual_image("images/allocation_before.png", "過去の予算配分")
    st.write("**【分析の目的】** 実際のマーケティング活動で実行された過去の予算配分比率（現状）を再確認します。")

    st.subheader("⑬ 最適化前後の予算配分比較（最適化後）")
    display_manual_image("images/allocation_after.png", "最適化後の予算配分")
    st.write("**【分析の目的】** AIがKPI最大化の観点から算出した「理想的な予算配分」を提示します。")

    st.subheader("⑭ 最適化による費用とKPIの増減（差分）")
    display_manual_image("images/spend_delta.png", "費用の増減 (Spend Delta)")
    display_manual_image("images/outcome_delta.png", "KPIの増減 (Outcome Delta)")
    st.write("**【分析の目的】** 最適化によって「どの予算を削り、どこに増やすか」と「結果として全体のKPIがどう純増するか」を定量化します。")

    st.subheader("⑮ 最適化後のレスポンスカーブ")
    display_manual_image("images/response_curves_opt.png", "最適化後のレスポンスカーブ")
    st.write("**【分析の目的】** 新しい予算配分において、各メディアが収穫逓減カーブのどの位置に到達しているかを確認し、アロケーションの妥当性を評価します。")

# =====================================================================
# ページB：分析ダッシュボード
# =====================================================================
elif page == "📊 分析ダッシュボード":
    st.title("Meridian MMM 分析ダッシュボード")

    st.header("1. データ設定")
    uploaded_file = st.file_uploader("分析用CSVデータをアップロードしてください", type="csv")

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        date_col = [col for col in df.columns if 'date' in col.lower()][0]
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(by=date_col).set_index(date_col)
        
        col_agg, col_target, col_media = st.columns(3)
        with col_agg:
            agg_level = st.radio("データの集計単位", ('週別', '日別'))
            if agg_level == '週別':
                df = df.resample('W-MON').sum()
        with col_target:
            target_col = st.selectbox("目的変数（KPI）", df.columns)
        with col_media:
            media_cols = st.multiselect("説明変数（メディア費用）", [col for col in df.columns if col != target_col])

        if target_col and media_cols:
            st.markdown("---")
            st.header("2. データの基礎分析 (EDA)")
            with st.expander("🔍 欠損値と相関関係を確認する", expanded=False):
                col_eda1, col_eda2 = st.columns(2)
                with col_eda1:
                    st.subheader("欠損値の確認")
                    check_cols = [target_col] + media_cols
                    st.dataframe(df[check_cols].isnull().sum().reset_index().rename(columns={'index':'変数名', 0:'欠損値の数'}), use_container_width=True)
                with col_eda2:
                    st.subheader("変数間の相関関係 (Heatmap)")
                    fig_corr, ax_corr = plt.subplots(figsize=(6, 5))
                    sns.heatmap(df[check_cols].corr(), annot=True, cmap='Blues', fmt=".2f", ax=ax_corr, vmin=-1, vmax=1, center=0, square=True)
                    st.pyplot(fig_corr)

            st.markdown("---")
            st.header("3. モデル構築の実行")
            min_date, max_date = df.index.min().date(), df.index.max().date()
            col_train, col_test = st.columns(2)
            with col_train:
                train_start = st.date_input("分析開始日", min_date, min_value=min_date, max_value=max_date)
                train_end = st.date_input("分析終了日", min_date + datetime.timedelta(days=int((max_date-min_date).days * 0.8)))

            st.subheader("⚙️ MCMCパラメータ設定")
            with st.expander("計算の重さや精度を調整する", expanded=True):
                col_p1, col_p2, col_p3, col_p4 = st.columns(4)
                with col_p1: user_n_chains = st.number_input("n_chains", min_value=1, max_value=8, value=2)
                with col_p2: user_n_adapt = st.number_input("n_adapt", min_value=100, max_value=5000, value=500, step=100)
                with col_p3: user_n_burnin = st.number_input("n_burnin", min_value=100, max_value=5000, value=500, step=100)
                with col_p4: user_n_keep = st.number_input("n_keep", min_value=500, max_value=10000, value=1000, step=500)

            if st.button("Meridian で分析を開始する", type="primary"):
                with st.spinner("MCMCサンプリングを実行中です..."):
                    for key in ['mmm_model', 'optim_result']:
                        if key in st.session_state: del st.session_state[key]
                            
                    df_train = df.loc[train_start:train_end]
                    df_train_reset = df_train.reset_index().rename(columns={date_col: 'time'})
                    
                    builder = data_frame_input_data_builder.DataFrameInputDataBuilder(kpi_type='non_revenue')
                    builder = builder.with_kpi(df_train_reset, kpi_col=target_col)
                    
                    try:
                        builder = builder.with_media(df_train_reset, media_cols=media_cols, media_spend_cols=media_cols, media_channels=media_cols)
                    except Exception as e:
                        st.error(f"メディアデータの読み込みに失敗しました: {e}"); st.stop()
                        
                    input_data = builder.build()
                    model = meridian_model.Meridian(input_data)
                    model.sample_prior(user_n_keep)
                    model.sample_posterior(n_chains=user_n_chains, n_adapt=user_n_adapt, n_burnin=user_n_burnin, n_keep=user_n_keep)
                    
                    st.session_state['mmm_model'] = model
                    st.session_state['media_cols'] = media_cols
                    st.session_state['df_train'] = df_train
                    st.success("✅ 計算が完了しました！下部のレポートを確認してください。")

            # =========================================================
            # 4. 分析結果レポート
            # =========================================================
            if 'mmm_model' in st.session_state:
                model = st.session_state['mmm_model']
                
                st.markdown("---")
                st.header("4. 分析結果レポート")
                
                tab_diag, tab_res, tab_opt = st.tabs(["🔍 ＃モデル診断", "📊 ＃結果・メディア評価", "💰 ＃予算最適化"])
                
                with tab_diag:
                    st.markdown("### ＃モデル診断")
                    diag_obj = visualizer.ModelDiagnostics(model)
                    
                    st.subheader("① 収束診断")
                    st_altair_with_download(diag_obj.plot_rhat_boxplot(), "rhat_boxplot.png")
                    
                    st.subheader("② 予測精度")
                    st.write("※ こちらは表データのため、スクリーンショットを撮影して保存してください。")
                    st.dataframe(diag_obj.predictive_accuracy_table(), use_container_width=True)
                    
                    st.subheader("③ 事前分布と事後分布の比較")
                    st_altair_with_download(diag_obj.plot_prior_and_posterior_distribution(), "prior_posterior.png")

                with tab_res:
                    st.markdown("### ＃結果・メディア評価")
                    fit_obj = visualizer.ModelFit(model)
                    summary_obj = visualizer.MediaSummary(model)
                    effects_obj = visualizer.MediaEffects(model)
                    
                    st.subheader("④ モデルの当てはまり（Model Fit）")
                    st_altair_with_download(fit_obj.plot_model_fit(), "model_fit.png")
                    
                    st.subheader("⑤ メディア貢献度の内訳（ウォーターフォール）")
                    st_altair_with_download(summary_obj.plot_contribution_waterfall_chart(), "waterfall.png")
                    
                    col_r1, col_r2 = st.columns(2)
                    with col_r1:
                        st.subheader("⑥ メディア貢献度の割合")
                        st_altair_with_download(summary_obj.plot_contribution_pie_chart(), "pie_chart.png")
                    with col_r2:
                        st.subheader("⑦ ROI（投資対効果）")
                        st_altair_with_download(summary_obj.plot_roi_bar_chart(), "roi.png")

                    st.subheader("⑧ 獲得単価（CPIK）")
                    st_altair_with_download(summary_obj.plot_cpik(), "cpik.png")
                        
                    st.subheader("⑨ メディア別貢献度の時系列推移と順位変動")
                    st_altair_with_download(summary_obj.plot_channel_contribution_area_chart(), "area_chart.png")
                    st_altair_with_download(summary_obj.plot_channel_contribution_bump_chart(), "bump_chart.png")

                    st.subheader("⑩ 残存効果（Adstock Decay）")
                    st_altair_with_download(effects_obj.plot_adstock_decay(), "adstock.png")
                    
                    st.subheader("⑪ 飽和効果・収穫逓減（Hill Curves）")
                    hill_curves = effects_obj.plot_hill_curves()
                    if isinstance(hill_curves, dict):
                        for ch_name, chart in hill_curves.items():
                            st.write(f"▼ {ch_name}")
                            try: st_altair_with_download(chart, f"hill_curves_{ch_name}.png")
                            except Exception: st.vega_lite_chart(chart, use_container_width=True)
                    else:
                        st_altair_with_download(hill_curves, "hill_curves.png")

                with tab_opt:
                    st.markdown("### ＃予算最適化")
                    
                    if 'optim_result' not in st.session_state:
                        with st.spinner("予算最適化シミュレーションを実行中..."):
                            try:
                                budget_optimizer = optimizer.BudgetOptimizer(model)
                                st.session_state['optim_result'] = budget_optimizer.optimize()
                            except Exception as e:
                                st.error(f"最適化の実行中にエラーが発生しました: {e}"); st.stop()

                    if 'optim_result' in st.session_state:
                        opt_res = st.session_state['optim_result']
                        
                        st.subheader("⑫ 最適化前後の予算配分比較（過去の実績）")
                        st_altair_with_download(opt_res.plot_budget_allocation(optimized=False), "allocation_before.png")
                        
                        st.subheader("⑬ 最適化前後の予算配分比較（最適化後）")
                        st_altair_with_download(opt_res.plot_budget_allocation(optimized=True), "allocation_after.png")

                        st.subheader("⑭ 最適化による費用とKPIの増減（差分）")
                        st_altair_with_download(opt_res.plot_spend_delta(), "spend_delta.png")
                        st_altair_with_download(opt_res.plot_incremental_outcome_delta(), "outcome_delta.png")

                        st.subheader("⑮ 最適化後のレスポンスカーブ")
                        st_altair_with_download(opt_res.plot_response_curves(), "response_curves_opt.png")