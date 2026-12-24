import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import datetime
import os
import json
from openai import OpenAI

st.set_page_config(page_title="專屬 AI 投資助理", page_icon="📈", layout="wide")

# ==========================================
# 💾 永久記憶卡系統
# ==========================================
REPORT_FILE = "ai_reports_history.json"
INVENTORY_FILE = "my_inventory.csv"

def load_reports():
    if os.path.exists(REPORT_FILE):
        with open(REPORT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_reports(data):
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

def get_stock_name(stock_id):
    stock_names = {
        "2330": "台積電", "2317": "鴻海", "2603": "長榮", "3231": "緯創",
        "2382": "廣達", "2615": "萬海", "3034": "聯詠", "2303": "聯電",
        "1519": "華城", "2454": "聯發科", "3324": "雙鴻", "1504": "東元",
        "3017": "奇鋐", "2363": "矽統", "3450": "聯鈞", "1301": "台塑", 
        "1326": "台化", "2002": "中鋼"
    }
    return stock_names.get(str(stock_id), "未知名稱")

# ==========================================
# 1. 側邊欄設定
# ==========================================
st.sidebar.title("🤖 系統控制台")
selected_date = st.sidebar.date_input("📅 選擇日期 (時光機)", datetime.date.today())
st.sidebar.markdown("---")
st.sidebar.subheader("🧠 啟動大腦")
api_key = st.sidebar.text_input("🔑 請輸入 OpenAI API Key", type="password")

# ==========================================
# 2. 核心函數區 (加入 DataFrame 降維打擊魔法)
# ==========================================
@st.cache_data 
def scan_stocks(stock_list, target_date):
    results_long, results_short, debug_data = [], [], []
    my_bar = st.progress(0, text=f"穿越至 {target_date}，抓取資料中...")
    
    end_date_str = (target_date + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
    start_date_str = (target_date - datetime.timedelta(days=40)).strftime('%Y-%m-%d')
    
    for i, stock in enumerate(stock_list):
        try:
            ticker = f"{stock}.TW"
            df = yf.download(ticker, start=start_date_str, end=end_date_str, progress=False)
            if len(df) < 20: continue 
            
            # 🌟 降維打擊：如果 yfinance 回傳雙層表格，強制壓平！
            if df.columns.nlevels > 1:
                df.columns = df.columns.droplevel(1)
            
            df['5MA'] = df['Close'].rolling(5).mean()
            df['10MA'] = df['Close'].rolling(10).mean()
            df['20MA'] = df['Close'].rolling(20).mean()
            
            close_T, open_T, high_T = float(df['Close'].iloc[-1]), float(df['Open'].iloc[-1]), float(df['High'].iloc[-1])
            vol_T, vol_T1 = float(df['Volume'].iloc[-1]) / 1000, float(df['Volume'].iloc[-2]) / 1000
            ma5, ma10, ma20 = float(df['5MA'].iloc[-1]), float(df['10MA'].iloc[-1]), float(df['20MA'].iloc[-1])
            
            stock_name = get_stock_name(stock)
            debug_data.append({"代號": stock, "名稱": stock_name, "收盤價": round(close_T, 2), "昨量/今量": f"{round(vol_T1,0)}/{round(vol_T,0)}", "K線": "🔴紅" if close_T > open_T else "🟢黑", "多頭?": "✅" if (ma5 > ma10 > ma20) else "❌"})
            
            if (ma5 > ma10 > ma20) and (close_T > open_T) and (vol_T > vol_T1):
                results_long.append({"股票代號": stock, "股票名稱": stock_name, "收盤價": round(close_T, 2), "成交量(張)": round(vol_T, 0), "推薦理由": "均線多頭+帶量紅K起漲"})
            upper_shadow_ratio = (high_T - max(open_T, close_T)) / close_T
            if (vol_T > 3000) and (open_T > close_T) and (upper_shadow_ratio > 0.015):
                results_short.append({"股票代號": stock, "股票名稱": stock_name, "收盤價": round(close_T, 2), "成交量(張)": round(vol_T, 0), "推薦理由": "高檔爆量+長上影線黑K"})
        except Exception:
            continue 
        my_bar.progress((i + 1) / len(stock_list), text=f"掃描 {stock}...")
    my_bar.empty() 
    return pd.DataFrame(results_long), pd.DataFrame(results_short), pd.DataFrame(debug_data)

@st.cache_data 
def scan_cycle_stocks(stock_list, target_date):
    cycle_results, error_logs = [], []
    my_bar = st.progress(0, text=f"AI 正在調閱 {target_date} 往前推 5 年之數據...")
    
    end_date_str = (target_date + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
    start_date_str = (target_date - datetime.timedelta(days=365 * 5)).strftime('%Y-%m-%d')
    
    for i, stock in enumerate(stock_list):
        try:
            yf_stock = yf.Ticker(f"{stock}.TW")
            hist = yf.download(f"{stock}.TW", start=start_date_str, end=end_date_str, progress=False)
            
            if len(hist) < 200: 
                error_logs.append(f"{stock}: 歷史資料不足")
                continue
                
            # 🌟 降維打擊！
            if hist.columns.nlevels > 1:
                hist.columns = hist.columns.droplevel(1)
            
            close = hist["Close"]
            current_price = float(close.iloc[-1])
            high_3y = float(close.tail(252 * 3).max())
            drawdown_3y = (current_price - high_3y) / high_3y
            
            try:
                info = yf_stock.info
                current_pb, bvps = info.get("priceToBook", np.nan), info.get("bookValue", np.nan)
            except Exception as e:
                current_pb, bvps = np.nan, np.nan
                error_logs.append(f"{stock}: 無法取得基本面 PB ({e})")
                
            pb_percentile = 50.0 
            if not np.isnan(current_pb) and not np.isnan(bvps) and bvps > 0:
                pb_percentile = ((close / bvps).dropna() < current_pb).mean() * 100
                
            ma20 = close.rolling(20).mean()
            bb_width = (4 * close.rolling(20).std()) / ma20
            bb_squeeze_pct = 50.0
            if len(bb_width) >= 126: 
                bb_squeeze_pct = (bb_width.tail(126).dropna() < float(bb_width.iloc[-1])).mean() * 100
                
            above_ma20 = current_price > float(ma20.iloc[-1])

            val_score = max(0, (30 - pb_percentile) / 30 * 40) if pb_percentile <= 30 else 0
            dd_score = 20 if drawdown_3y <= -0.30 else 0
            qual_score = 20 # 預設防禦及格
            tech_score = 20 if (bb_squeeze_pct <= 25 and above_ma20) else 0
            total_score = round(val_score + dd_score + qual_score + tech_score, 1)

            if total_score > 0:
                cycle_results.append({"股票代號": stock, "股票名稱": get_stock_name(stock), "綜合週期評分": total_score, "近3年回檔幅度": f"{drawdown_3y:.1%}", "5年淨值比分位數": f"PR {round(pb_percentile, 1)}", "站上月線且壓縮": "✅" if (bb_squeeze_pct <= 25 and above_ma20) else "❌"})
        
        except Exception as e:
            error_logs.append(f"{stock}: 嚴重錯誤 ({str(e)})")
            continue
            
        my_bar.progress((i + 1) / len(stock_list), text=f"正在解析 {stock}...")
        
    my_bar.empty()
    df_result = pd.DataFrame(cycle_results)
    if not df_result.empty:
        df_result = df_result.sort_values(by="綜合週期評分", ascending=False).reset_index(drop=True)
    return df_result, error_logs 

@st.cache_data(ttl=86400, show_spinner=False) 
def get_ai_analysis(api_key, stock_id, score, drawdown, pb_rank, target_date):
    client = OpenAI(api_key=api_key)
    ticker = yf.Ticker(f"{stock_id}.TW")
    news_titles = [news.get('title', '') for news in ticker.info.get('news', [])[:3]] if ticker.info.get('news') else ["無重大新聞"]
    prompt = f"分析標的：{stock_id} {get_stock_name(stock_id)}\n時間點：{target_date}\n【量化週期指標】：系統評分:{score}分 / 回檔:{drawdown} / PB分位數:{pb_rank}\n【近期新聞】：\n{chr(10).join(news_titles)}\n請用繁體中文回覆：1.週期位階判斷 2.新聞情緒檢視 3.操作建議。"
    return client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": prompt}], temperature=0.7).choices[0].message.content

# ==========================================
# 3. 網站主畫面
# ==========================================
st.title(f"📈 {selected_date} AI 盤後分析報告")
watch_list = ["2330", "2317", "2603", "3231", "2382", "2615", "3034", "2303", "1519", "2454", "3324", "1504", "3017", "2363", "3450", "1301", "1326", "2002"]

tab1, tab2, tab3 = st.tabs(["🚀 當沖選股清單", "💎 市場週期反向建倉清單", "🚨 庫存出場警告"])

with tab1:
    st.subheader("🤖 雙向策略掃描雷達")
    if st.button("▶️ 執行技術面掃描"):
        df_long, df_short, df_debug = scan_stocks(watch_list, selected_date)
        st.markdown("### 🔥 【做多觀察池】")
        if not df_long.empty: st.dataframe(df_long, use_container_width=True)
        else: st.info("無符合標的。")
            
        st.markdown("### 🧊 【做空觀察池】")
        if not df_short.empty: st.dataframe(df_short, use_container_width=True)
        else: st.info("無符合標的。")
            
        with st.expander("👀 點我查看 AI 剛才抓取的原始數據"):
            st.dataframe(df_debug, use_container_width=True)

with tab2:
    st.subheader("💎 嚴選《市場週期》底部反轉潛力股")
    
    if "saved_reports_db" not in st.session_state:
        st.session_state["saved_reports_db"] = load_reports()

    if st.button("▶️ 執行 5 年期週期量化運算 (約需10-20秒)"):
        df_cycle, error_logs = scan_cycle_stocks(watch_list, selected_date)
        st.session_state['cycle_list'] = df_cycle
        st.session_state['error_logs'] = error_logs
        
    if 'cycle_list' in st.session_state:
        df_cycle = st.session_state['cycle_list']
        error_logs = st.session_state.get('error_logs', [])
        
        if not df_cycle.empty:
            st.success(f"✅ 運算完成！系統抓出 {len(df_cycle)} 檔具備底部特徵的標的：")
            st.dataframe(df_cycle, use_container_width=True)
            st.markdown("---")
            
            for index, row in df_cycle.iterrows():
                stock_id = row['股票代號']
                stock_name = row['股票名稱']
                with st.expander(f"👀 展開查看 【{stock_id} {stock_name}】 的反向投資診斷"):
                    if stock_id not in st.session_state["saved_reports_db"]:
                        if st.button(f"✨ 讓 AI 大師分析 {stock_name}", key=f"btn_{stock_id}"):
                            if not api_key: st.error("⚠️ 請先輸入 API Key 喔！")
                            else:
                                with st.spinner(f"AI 正在評估 {stock_name}..."):
                                    try:
                                        report = get_ai_analysis(api_key, stock_id, row['綜合週期評分'], row['近3年回檔幅度'], row['5年淨值比分位數'], selected_date)
                                        report_with_date = f"*(分析日期：{selected_date})*\n\n" + report
                                        st.session_state["saved_reports_db"][stock_id] = report_with_date
                                        save_reports(st.session_state["saved_reports_db"])
                                        st.rerun() 
                                    except Exception as e:
                                        st.error(f"分析失敗 ({e})")
                    else:
                        st.success("✅ 報告已永久儲存。")
                        st.markdown(st.session_state["saved_reports_db"][stock_id])
                        if st.button("🗑️ 刪除舊報告", key=f"del_{stock_id}"):
                            del st.session_state["saved_reports_db"][stock_id]
                            save_reports(st.session_state["saved_reports_db"])
                            st.rerun()
        else:
            st.info(f"📅 系統已完成 {selected_date} 的掃描，無標的符合底部條件。")
            
        if error_logs:
            with st.expander("🛠️ 系統除錯紀錄 (若未抓到股票請點此查看)"):
                st.write("以下股票在抓取資料時遭到 Yahoo 財經阻擋或發生錯誤：")
                for err in error_logs:
                    st.warning(err)

with tab3:
    st.subheader("🚨 互動式庫存管理與出場監控")
    if "my_inventory" not in st.session_state:
        if os.path.exists(INVENTORY_FILE): st.session_state["my_inventory"] = pd.read_csv(INVENTORY_FILE, dtype=str)
        else: st.session_state["my_inventory"] = pd.DataFrame(columns=["股票代號", "股票名稱", "持股成本", "持有股數", "備註"])
            
    edited_df = st.data_editor(st.session_state["my_inventory"], num_rows="dynamic", use_container_width=True)
    if not edited_df.equals(st.session_state["my_inventory"]):
        st.session_state["my_inventory"] = edited_df
        edited_df.to_csv(INVENTORY_FILE, index=False, encoding="utf-8-sig")
        st.success("💾 庫存異動已存檔！")

    st.markdown("---")
    if st.button("🔍 讓 AI 診斷目前庫存是否該出場"):
        if edited_df.empty or edited_df["股票代號"].isnull().all() or edited_df["股票代號"].eq("").all():
            st.warning("您還沒輸入任何股票喔！")
        else:
            with st.spinner(f"AI 正在調閱 {selected_date} 的報價..."):
                diagnosis_results = []
                end_date_str = (selected_date + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
                start_date_str = (selected_date - datetime.timedelta(days=40)).strftime('%Y-%m-%d')
                
                for index, row in edited_df.iterrows():
                    stock_id = str(row.get("股票代號", "")).strip()
                    if not stock_id: continue 
                    try: cost = float(row.get("持股成本", 0))
                    except: cost = 0
                        
                    try:
                        ticker = f"{stock_id}.TW"
                        df = yf.download(ticker, start=start_date_str, end=end_date_str, progress=False)
                        if len(df) > 0:
                            # 🌟 降維打擊！
                            if df.columns.nlevels > 1: df.columns = df.columns.droplevel(1)
                                
                            current_price = float(df['Close'].iloc[-1])
                            ma20 = float(df['Close'].rolling(20).mean().iloc[-1])
                            roi = ((current_price - cost) / cost * 100) if cost > 0 else 0
                            
                            status, action = "🟢 安全續抱", "目前技術面與成本皆在安全範圍。"
                            if current_price < ma20:
                                status, action = "🚨 技術面破線", "已跌破月線(20MA)，趨勢轉弱，建議準備減碼！"
                            if cost > 0 and roi <= -7: 
                                status, action = "💀 達停損點", f"虧損已達 {roi:.1f}%，請嚴格執行紀律停損出場！"
                                
                            diagnosis_results.append({"股票代號": stock_id, "股票名稱": get_stock_name(stock_id), f"結算價": round(current_price, 2), "持股成本": cost, "報酬(%)": f"{roi:.1f}%", "月線": round(ma20, 2), "狀態": status, "建議": action})
                    except Exception as e:
                        continue
                
                if diagnosis_results:
                    st.success("✅ AI 診斷完畢！")
                    st.dataframe(pd.DataFrame(diagnosis_results), use_container_width=True)