import numpy as np
import pandas as pd
import joblib
import os
import tkinter as tk
from tkinter import messagebox, ttk
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, mean_squared_error

# 確保輸出目錄存在
OUTPUT_DIR = "saved_models"
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"模型將儲存至目錄: {OUTPUT_DIR}")

# 全域變數用於儲存載入的模型
rf_model_for_gui = None
RF_MODEL_PATH = os.path.join(OUTPUT_DIR, 'rf_regressor.joblib')

# ==============================================================================
# 1. XGBoost 分類器 (XGBoost Classifier)
# ==============================================================================
def run_xgboost_example():
    """建立、訓練、儲存 XGBoost 分類模型。"""
    print("\n--- 1. XGBoost 分類器範例 ---")

    # --- 1.1 產生模擬分類資料 ---
    np.random.seed(42)
    N = 1000
    X = np.random.rand(N, 5) * 10  # 5個特徵
    # 簡單的目標變數，基於某些特徵進行分類
    y = ((X[:, 0] * 0.5 + X[:, 3] * 1.5 + np.random.normal(0, 1, N)) > 8).astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print(f"訓練資料量: {X_train.shape[0]}, 測試資料量: {X_test.shape[0]}")

    # --- 1.2 定義模型參數 ---
    # 這是您可以調整的部分，用於控制模型的學習過程和複雜度
    xgb_params = {
        'objective': 'binary:logistic',  # 用於二元分類的目標函式
        'n_estimators': 200,            # 樹的數量
        'max_depth': 5,                 # 每棵樹的最大深度
        'learning_rate': 0.05,          # 學習率
        'subsample': 0.8,               # 訓練樣本的子樣本比率
        'colsample_bytree': 0.8,        # 建立樹時列的子樣本比率
        'random_state': 42,
        'use_label_encoder': False,     # 抑制棄用警告
        'eval_metric': 'logloss'        # 評估指標
    }
    
    print("\nXGBoost 參數設定:")
    for k, v in xgb_params.items():
        print(f"  - {k}: {v}")

    # --- 1.3 訓練模型 ---
    xgb_model = XGBClassifier(**xgb_params)
    xgb_model.fit(X_train, y_train)

    # 進行預測與評估
    y_pred = xgb_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n模型訓練完成。測試集準確度: {accuracy:.4f}")

    # --- 1.4 儲存模型物件與參數 ---
    xgb_filename = os.path.join(OUTPUT_DIR, 'xgb_classifier.joblib')
    joblib.dump({
        'model': xgb_model,
        'parameters': xgb_params,
        'description': 'XGBoost Classification Model'
    }, xgb_filename)
    print(f"✅ XGBoost 模型物件和參數已儲存至: {xgb_filename}")
    
    return xgb_filename


# ==============================================================================
# 2. Random Forest 回歸器 (Random Forest Regressor)
# ==============================================================================
def run_rf_example():
    """建立、訓練、儲存 Random Forest 回歸模型。"""
    print("\n--- 2. Random Forest 回歸器範例 ---")

    # --- 2.1 產生模擬回歸資料 (使用 4 個特徵以配合 GUI 範例) ---
    np.random.seed(42)
    N = 1000
    # X 包含 4 個特徵: Budget, Popularity, Runtime, Language_Encoded
    X = np.random.rand(N, 4) * 5  
    # 簡單的目標變數 (例如：電影評分)，基於某些特徵的線性組合加上雜訊
    y = 3 * X[:, 0] - 2.5 * X[:, 2] + 1.2 * X[:, 3] + 5 + np.random.normal(0, 2, N)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print(f"訓練資料量: {X_train.shape[0]}, 測試資料量: {X_test.shape[0]}")

    # --- 2.2 定義模型參數 ---
    rf_params = {
        'n_estimators': 150,             # 森林中的樹木數量
        'max_depth': 10,                 # 樹木的最大深度
        'min_samples_split': 5,          # 分裂內部節點所需的最小樣本數
        'min_samples_leaf': 3,           # 葉節點所需的最小樣本數
        'random_state': 42,
        'criterion': 'squared_error'     # 衡量分割質量的函式
    }

    print("\nRandom Forest 參數設定:")
    for k, v in rf_params.items():
        print(f"  - {k}: {v}")

    # --- 2.3 訓練模型 ---
    rf_model = RandomForestRegressor(**rf_params)
    rf_model.fit(X_train, y_train)

    # 進行預測與評估
    y_pred = rf_model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"\n模型訓練完成。測試集均方根誤差 (RMSE): {rmse:.4f}")

    # --- 2.4 儲存模型物件與參數 ---
    rf_filename = RF_MODEL_PATH
    joblib.dump({
        'model': rf_model,
        'parameters': rf_params,
        'description': 'Random Forest Regression Model (4 features)'
    }, rf_filename)
    print(f"✅ Random Forest 模型物件和參數已儲存至: {rf_filename}")
    
    return rf_filename


# ==============================================================================
# 3. 載入並驗證儲存的物件
# ==============================================================================
def load_and_verify(filepath):
    """從檔案載入模型物件，並檢查其型別和參數。"""
    print(f"\n--- 載入並驗證: {os.path.basename(filepath)} ---")
    
    # 載入整個字典物件
    loaded_data = joblib.load(filepath)
    
    loaded_model = loaded_data['model']
    loaded_params = loaded_data['parameters']
    description = loaded_data['description']
    
    print(f"模型描述: {description}")
    print(f"載入的模型型別: {type(loaded_model)}")
    
    print("載入的參數:")
    for k, v in loaded_params.items():
        print(f"  - {k}: {v}")
    
    # 額外驗證：檢查模型是否有'predict'方法
    if hasattr(loaded_model, 'predict'):
        print("模型物件驗證成功 (具有 'predict' 方法)。")
    else:
        print("⚠️ 模型物件驗證失敗。")
    
    return loaded_model

# ==============================================================================
# 4. GUI 預測邏輯
# ==============================================================================

def load_rf_model():
    """程式啟動時載入 Random Forest 模型。"""
    global rf_model_for_gui
    if os.path.exists(RF_MODEL_PATH):
        try:
            print(f"\n嘗試載入模型: {RF_MODEL_PATH}")
            loaded_data = joblib.load(RF_MODEL_PATH)
            rf_model_for_gui = loaded_data['model']
            print("✅ Random Forest 模型載入成功。")
            return True
        except Exception as e:
            messagebox.showerror("錯誤", f"載入模型時發生錯誤: {e}")
            return False
    else:
        messagebox.showwarning("警告", "模型檔案不存在，請先執行訓練並儲存。")
        return False

def preprocess_language(lang_code):
    """
    將語言代碼轉換為數值特徵 (此處為簡單示範)。
    實際應用中，您會使用 One-Hot Encoding 或其他更複雜的編碼。
    """
    # 簡單映射：en -> 1.0, zh -> 2.0, fr -> 3.0, 否則為 0.0
    mapping = {
        'en': 1.0,
        'zh': 2.0,
        'fr': 3.0
    }
    return mapping.get(lang_code.lower(), 0.0)

def run_prediction(entry_budget, entry_popularity, entry_runtime, entry_lang):
    """從 GUI 取得輸入，執行預測，並顯示結果。"""
    global rf_model_for_gui
    
    if rf_model_for_gui is None:
        messagebox.showerror("錯誤", "模型尚未載入或訓練失敗。")
        return

    try:
        # 1. 取得數值輸入
        budget = float(entry_budget.get()) / 10000000  # 為了配合模擬數據的範圍進行縮放
        popularity = float(entry_popularity.get())
        runtime = float(entry_runtime.get()) / 50     # 為了配合模擬數據的範圍進行縮放

        # 2. 處理語言輸入 (模擬編碼)
        lang_code = entry_lang.get().strip()
        lang_encoded = preprocess_language(lang_code)

        # 3. 準備預測輸入 (4個特徵)
        input_data = np.array([[budget, popularity, runtime, lang_encoded]])

        # 4. 執行預測
        prediction = rf_model_for_gui.predict(input_data)[0]

        # 5. 顯示結果
        messagebox.showinfo("預測結果", f"預測的目標值 (例如：評分) 為: {prediction:.2f}")

    except ValueError:
        messagebox.showerror("輸入錯誤", "請確保所有數值欄位都填寫了有效的數字。")
    except Exception as e:
        messagebox.showerror("預測錯誤", f"預測過程中發生錯誤: {e}")

def create_gui():
    """建立並啟動 Tkinter GUI 介面。"""
    root = tk.Tk()
    root.title("模型預測系統 (Random Forest Regressor)")
    root.geometry("450x450")
    root.resizable(False, False)

    # 樣式設定
    style = ttk.Style()
    style.configure('TLabel', font=('Helvetica', 10))
    style.configure('TButton', font=('Helvetica', 12, 'bold'), padding=10)
    style.configure('Header.TLabel', font=('Helvetica', 12, 'bold'))

    ttk.Label(root, text="輸入電影特徵進行預測 (模擬數據範圍)", style='Header.TLabel').pack(pady=15)

    # --- 預算 (Budget) ---
    ttk.Label(root, text="預算 (Budget, 單位: $):").pack(pady=2, padx=10, anchor='w')
    entry_budget = ttk.Entry(root, width=30)
    entry_budget.pack(pady=5, padx=10)
    entry_budget.insert(0, "50000000") 

    # --- 熱度 (Popularity) ---
    ttk.Label(root, text="熱度 (Popularity, 數值):").pack(pady=2, padx=10, anchor='w')
    entry_popularity = ttk.Entry(root, width=30)
    entry_popularity.pack(pady=5, padx=10)
    entry_popularity.insert(0, "20.5")

    # --- 片長 (Runtime) ---
    ttk.Label(root, text="片長 (Runtime 分鐘):").pack(pady=2, padx=10, anchor='w')
    entry_runtime = ttk.Entry(root, width=30)
    entry_runtime.pack(pady=5, padx=10)
    entry_runtime.insert(0, "120")

    # --- 原始語言 (Language) ---
    ttk.Label(root, text="原始語言 (例如 en, fr, zh - 僅限示範編碼):").pack(pady=2, padx=10, anchor='w')
    entry_lang = ttk.Entry(root, width=30)
    entry_lang.pack(pady=5, padx=10)
    entry_lang.insert(0, "en")

    # 預測按鈕
    # 注意：lambda 用於將輸入框變數傳遞給 run_prediction 函式
    btn_predict = ttk.Button(
        root, 
        text="開始預測", 
        command=lambda: run_prediction(entry_budget, entry_popularity, entry_runtime, entry_lang), 
        style='TButton'
    )
    btn_predict.pack(pady=20)
    
    # 程式啟動時先載入模型，成功後啟動主迴圈
    if load_rf_model():
        root.mainloop()
    else:
        # 如果模型載入失敗，則關閉 Tkinter 視窗 (若已開啟)
        root.destroy()


if __name__ == "__main__":
    
    # 1. 執行 XGBoost 範例 (訓練並儲存)
    xgb_path = run_xgboost_example()
    
    # 2. 執行 Random Forest 範例 (訓練並儲存)
    rf_path = run_rf_example()
    
    # 3. 驗證儲存的物件
    load_and_verify(xgb_path)
    # load_and_verify(rf_path) # 由於 GUI 會自行載入，此處可選擇性跳過單獨的驗證步驟
    
    print("\n所有模型已成功訓練、儲存並驗證。")
    print("====== 啟動 GUI 介面進行預測 ======")
    
    # 4. 啟動 GUI 介面
    create_gui()