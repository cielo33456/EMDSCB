import re
import os
import sys
from datetime import datetime, date, timedelta
import joblib
import pandas as pd
import numpy as np
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

from MDSCB import *
from utils import *

def feature_extract():
    start = date(2025, 6, 30)
    end   = date(2025, 9, 18)

    DATA_DATES = [
        (start + timedelta(days=i)).strftime("%m%d")
        for i in range((end - start).days + 1)
    ]

    SAVE_DIR = ""
    os.makedirs(SAVE_DIR, exist_ok=True)

    for day in DATA_DATES:
        print(f"\n處理 {day} 資料中...")
        print("時間: ", datetime.now())
        
        file_path = fr"data\{day}_access.txt"
        df_acs, bad = parse_access_log(file_path, year=2025, debug_bad_lines=True)
        
        file_path = fr"data\{day}_scanner.txt"
        df_scn = parse_scanner_log(file_path, year=2025)
            
        df = pd.concat([df_acs, df_scn], ignore_index=True)
        df_expanded = expand_url_columns_2(df, url_col="url")
        
        # --- 呼叫 path 與 query 的特徵提取並轉換為 NumPy Array ---
        # 使用 pd.DataFrame 將串列展開
        path_features = pd.DataFrame(df_expanded["full_path"].apply(path_extract).tolist())
        query_features = pd.DataFrame(df_expanded["query"].apply(query_extract).tolist())
        
        X_path = path_features.values
        X_query = query_features.values
        
        # --- 呼叫 BPE 與 TF-IDF 轉換 ---
        bpe_strs = BPE_encode(df_expanded["url"].tolist(), tokenizer_path="tokenizer_500v_decoded.json")
        X_tfidf = tfidf_transfer(bpe_strs, vectorizer_path="tfidf_model_50.pkl")
        
        df_expanded["hour"] = df_expanded["time"].dt.floor("H")
        
        host_ip_count = (
            df_expanded.groupby(["hour", "hostname"])["ip"]
            .nunique()
            .reset_index(name="unique_ips")
        )
        
        ip_host_count = (
            df_expanded.groupby(["hour", "ip"])["hostname"]
            .nunique()
            .reset_index(name="unique_hostnames")
        )
        
        path_visit_count = (
            df_expanded.groupby(["hour", "full_path"])
            .size()
            .reset_index(name="visit_count")
        )
        
        df_sta = df_expanded.merge(
            host_ip_count, on=["hour", "hostname"], how="left"
        ).merge(
            ip_host_count, on=["hour", "ip"], how="left"
        ).merge(
            path_visit_count, on=["hour", "full_path"], how="left"
        )
        
        df_sta["visit_count"] = df_sta["visit_count"].fillna(1).astype(int)
        
        # entropy相關
        ip_entropy_host = (
            df_expanded
            .groupby(["hour", "hostname"])["ip"]
            .apply(lambda s: shannon_entropy_from_series(s, base=2.0))
            .reset_index(name="ip_entropy_host_hour")
        )
        
        ip_entropy_host_norm = (
            df_expanded
            .groupby(["hour", "hostname"])["ip"]
            .agg(n_unique_ip=lambda s: s.nunique())
            .reset_index()
        )
        ip_entropy_host = ip_entropy_host.merge(ip_entropy_host_norm, on=["hour", "hostname"])
        ip_entropy_host["ip_entropy_host_hour_norm"] = ip_entropy_host.apply(
            lambda r: r["ip_entropy_host_hour"] / (np.log2(r["n_unique_ip"]) if r["n_unique_ip"] > 1 else 1.0),
            axis=1
        )
        ip_entropy_host = ip_entropy_host.drop(columns=["n_unique_ip"])
        
        host_entropy_ip = (
            df_expanded
            .groupby(["hour", "ip"])["hostname"]
            .apply(lambda s: shannon_entropy_from_series(s, base=2.0))
            .reset_index(name="hostname_entropy_ip_hour")
        )
        host_entropy_ip_norm = (
            df_expanded
            .groupby(["hour", "ip"])["hostname"]
            .agg(n_unique_hostname=lambda s: s.nunique())
            .reset_index()
        )
        host_entropy_ip = host_entropy_ip.merge(host_entropy_ip_norm, on=["hour", "ip"])
        host_entropy_ip["hostname_entropy_ip_hour_norm"] = host_entropy_ip.apply(
            lambda r: r["hostname_entropy_ip_hour"] / (np.log2(r["n_unique_hostname"]) if r["n_unique_hostname"] > 1 else 1.0),
            axis=1
        )
        host_entropy_ip = host_entropy_ip.drop(columns=["n_unique_hostname"])
        
        path_entropy_host = (
            df_expanded
            .groupby(["hour", "hostname"])["full_path"]
            .apply(lambda s: shannon_entropy_from_series(s, base=2.0))
            .reset_index(name="path_entropy_host_hour")
        )
        path_entropy_host_norm = (
            df_expanded
            .groupby(["hour", "hostname"])["full_path"]
            .agg(n_unique_path=lambda s: s.nunique())
            .reset_index()
        )
        path_entropy_host = path_entropy_host.merge(path_entropy_host_norm, on=["hour", "hostname"])
        path_entropy_host["path_entropy_host_hour_norm"] = path_entropy_host.apply(
            lambda r: r["path_entropy_host_hour"] / (np.log2(r["n_unique_path"]) if r["n_unique_path"] > 1 else 1.0),
            axis=1
        )
        path_entropy_host = path_entropy_host.drop(columns=["n_unique_path"])
        
        df_sta = df_sta.merge(ip_entropy_host, on=["hour", "hostname"], how="left")
        df_sta = df_sta.merge(host_entropy_ip, on=["hour", "ip"], how="left")
        df_sta = df_sta.merge(path_entropy_host, on=["hour", "hostname"], how="left")
        
        df_sta["ip_entropy_host_hour"] = df_sta["ip_entropy_host_hour"].fillna(0.0)
        df_sta["ip_entropy_host_hour_norm"] = df_sta["ip_entropy_host_hour_norm"].fillna(0.0)
        
        df_sta["hostname_entropy_ip_hour"] = df_sta["hostname_entropy_ip_hour"].fillna(0.0)
        df_sta["hostname_entropy_ip_hour_norm"] = df_sta["hostname_entropy_ip_hour_norm"].fillna(0.0)
        
        df_sta["path_entropy_host_hour"] = df_sta["path_entropy_host_hour"].fillna(0.0)
        df_sta["path_entropy_host_hour_norm"] = df_sta["path_entropy_host_hour_norm"].fillna(0.0)
        
        X_stat = df_sta[["unique_ips", "unique_hostnames", "visit_count"]].values
        X_entropy = df_sta[["ip_entropy_host_hour", "ip_entropy_host_hour_norm", "hostname_entropy_ip_hour", "hostname_entropy_ip_hour_norm", "path_entropy_host_hour", "path_entropy_host_hour_norm"]].values
        
        # 將所有特徵陣列合併為一個大矩陣
        X = np.hstack([X_path, X_query, X_tfidf, X_stat, X_entropy])
        
        y = df_sta["is_attack"].astype(int).values
        
        meta = {
            "hour": df_sta["hour"].values,
            "time": df_sta["time"].values,
            "ip": df_sta["ip"].values,
            "hostname": df_sta["hostname"].values,
            "raw_url": df_sta["url"].values,
            "day": day
        }
        
        joblib.dump((X, y, meta), os.path.join(SAVE_DIR, f"data_{day}.pkl"))

def model_train(DATA_DIR = "", schedule):

    theta = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    for the in theta:
        # 第一次load class並更改theta
        # model = MDSCB_Lite()
        # model.theta = the
        
        for start, end, md in schedule:
            print(f"訓練開始，theta={the}, 範圍: {start} ~ {end}, 現在時間: ", datetime.now())

            start_date = datetime.strptime(start, "%m%d")
            end_date = datetime.strptime(end, "%m%d")
            days = [
                (start_date + timedelta(days=i)).strftime("%m%d")
                for i in range((end_date - start_date).days + 1)
            ]
            eta = str(the).replace(".", "")
            # load model
            model = joblib.load(f"model_task{eta}_0701_{md}.pkl")
                        
            for day in days:
                pkl_path = os.path.join(DATA_DIR, f"data_{day}.pkl")
            
                X, y, meta = joblib.load(pkl_path)
                current_day = pd.to_datetime(f"2025-{day[:2]}-{day[2:]}").date()
                df_idx = pd.DataFrame({"hour": meta["hour"]})
            
                for hour, idx in df_idx.groupby("hour").groups.items():
                    # print(f"處理進度: {day} - {hour}, 現在時間: ", datetime.now())
                    hour_dt = pd.to_datetime(hour)
            
                    X_hour = X[idx]
                    y_hour = y[idx]
            
                    if len(np.unique(y_hour)) < 2:
                        # print(f"[SKIP] {day} - {hour} 類別不足")
                        continue
            
                    X_rdsample, y_rdsample = RandomUnderSampler(random_state=42).fit_resample(X_hour, y_hour)
                    classes = np.unique(y_hour)
                    
                    model.partial_fit(X_rdsample, y_rdsample, classes=classes)
        
            print(f"model_{the} 訓練結束, 現在時間: ", datetime.now())
            model_name = f"model_task{eta}_0701_{end}.pkl"
            joblib.dump(model, model_name)

def model_predict(DATA_DIR = "", schedule):
    tasks = ["09", "08", "07", "06", "05", "04", "03", "02", "01"]
    predict_records = {}
    predict_records["weightvote"] = []

    print("開始時間: ", datetime.now())
    records_tmp = []
    record_recall = {task: [] for task in tasks}

    WMA_BETA = 0.9
    wma_weights = {task: 1.0 for task in tasks}

    for start, end, mdl in schedule:
        start_date = datetime.strptime(start, "%m%d")
        end_date = datetime.strptime(end, "%m%d")
        DAYS = [
            (start_date + timedelta(days=i)).strftime("%m%d")
            for i in range((end_date - start_date).days + 1)
        ]
        for day in DAYS:       
            
            pkl_path = os.path.join(DATA_DIR, f"data_{day}.pkl")
            X, y, meta = joblib.load(pkl_path)
            df_idx = pd.DataFrame({"hour": meta["hour"]})
            current_day = pd.to_datetime(f"2025-{day[:2]}-{day[2:]}").date()
        
            for hour, idx in df_idx.groupby("hour").groups.items():
                # print(f"讀取資料 {hour}, 時間: ", datetime.now())
                hour_dt = pd.to_datetime(hour)
                    
                idx = meta["hour"] == hour
                X_hour = X[idx]
                y_hour = y[idx]
        
                all_preds = []
                current_hour_weights = []

                for task in tasks:
                    current_hour_weights.append(wma_weights[task])
                    clf = joblib.load(f"model_task{task}_0701_{mdl}.pkl")
                    y_pred_i = clf.predict(X_hour)   # shape: (n_samples,)
                    all_preds.append(y_pred_i)

                
                # shape: (n_models, n_samples)
                all_preds = np.array(all_preds)  # (9, N)
                wet = np.array(current_hour_weights) # (9,)
                weights = wet / np.sum(wet)
                y_pred_vote = (np.sum(weights[:, None] * all_preds, axis=0) >= 0.5).astype(int)

                weight_record = {}
                for i, task in enumerate(tasks):
                    rc = recall_score(y_hour, all_preds[i], pos_label=1, zero_division=0)
                    fn_rate = 1.0 - rc
                    wma_weights[task] = wma_weights[task] * (WMA_BETA ** fn_rate)
                    weight_record[f"wma_task{task}"] = wma_weights[task]
                    

                metrics = evaluate_binary_attack(y_hour, y_pred_vote)
        
                records_tmp.append({
                    "day": day,
                    "hour": hour,
                    **metrics,
                    **weight_record
                })
            
    predict_records["weightvote"] = pd.DataFrame(records_tmp)

    return predict_records

def driftscore(DATA_DIR = "", schedule):
    df_eval_ddds = {}

    prev_day_cache = {}  # 避免重複讀檔

    tasks = ["09", "08", "07", "06", "05", "04", "03", "02", "01"]

    mdes_records = {task: [] for task in tasks}

    for start, end, mdl in schedule:
        start_date = datetime.strptime(start, "%m%d")
        end_date = datetime.strptime(end, "%m%d")
        DAYS = [
            (start_date + timedelta(days=i)).strftime("%m%d")
            for i in range((end_date - start_date).days + 1)
        ]
        df_eval_ddds[start] = {}
        for day in DAYS:       
            print(f"讀取資料 {day}")
            
            pkl_path = os.path.join(DATA_DIR, f"data_{day}.pkl")
            X, y, meta = joblib.load(pkl_path)
            df_idx = pd.DataFrame({"hour": meta["hour"]})
            current_day = pd.to_datetime(f"2025-{day[:2]}-{day[2:]}").date()

            # ===== 找前一天 =====
            prev_day = (current_day - timedelta(days=1)).strftime("%m%d")
            print("prev day: ", prev_day, "current day: ", current_day)

            # 嘗試載入前一天
            if prev_day not in prev_day_cache:
                prev_path = os.path.join(DATA_DIR, f"data_{prev_day}.pkl")
                if os.path.exists(prev_path):
                    X_prev, y_prev, meta_prev = joblib.load(prev_path)
                    prev_day_cache[prev_day] = (X_prev, meta_prev)
                else:
                    print("prev_path is None")
                    prev_day_cache[prev_day] = None

            prev_data = prev_day_cache[prev_day]
            prev_day_cache[prev_day] = []

            for hour, _ in df_idx.groupby("hour").groups.items():
                print(f"讀取資料 {hour}, 時間: ", datetime.now())

                hour_dt = pd.to_datetime(hour)
                if hour_dt.date() != current_day:
                    print(f"[SKIP-ROTATE] {day} - {hour}")
                    continue
                    
                idx_mask = meta["hour"] == hour
                X_hour = X[idx_mask]
                y_hour = y[idx_mask]

                
                # feature importance 計算
                FI = []
                for task in tasks:
                # for midx, model in enumerate(models):
                    clf = joblib.load(f"model_task{task}_0701_{mdl}.pkl")              
                    fi = calculate_fi(X_hour, clf)
                    FI.append(fi)

                # FDDS 計算
                if prev_data is not None:
                    X_prev, meta_prev = prev_data

                    prev_idx_mask = meta_prev["hour"] == hour - pd.Timedelta(days=1)

                    X_prev_hour = X_prev[prev_idx_mask]

                    if len(X_prev_hour) > 0:
                        fdds = calculate_fdds(X_prev_hour, X_hour)

                    else:
                        print("prev data hour = None")
                        fdds = None
                else:
                    print("prev data = None")
                    fdds = None

                fdds = fdds if fdds is not None else -1

                for fi, task in zip(FI, tasks):
                    mdes = np.dot(fi, fdds)
            
                    record = {
                        "hour": hour,
                        "mdes": mdes,
                    }
                    for i in range(len(fi)):
                        record[f"fi_f{i}"] = fi[i]
                    for i in range(len(fdds)):
                        record[f"fdds_f{i}"] = fdds[i]
                        
                    mdes_records[task].append(record)

        for task in tasks:
            df_tmp = pd.DataFrame(mdes_records[task])
            df_eval_ddds[start][task] = df_tmp

        return df_eval_ddds

def main():
    DATA_DIR = ""
    schedule = [
            ("0711", "0720", "0710"),
            ("0721", "0731", "0720"),
            ("0801", "0807", "0731"),
            ("0808", "0814", "0807"),
            ("0815", "0821", "0814"),
            ("0822", "0828", "0821"),
            ("0829", "0904", "0828"),
            ("0905", "0911", "0904"),
            ("0912", "0918", "0911"),
        ]

    option = sys.argv[1]

    if option == 'f':
        feature_extract()
    elif option == 't':
        model_train(DATA_DIR, schedule)
    elif option == 'p':
        result = model_predict(DATA_DIR, schedule)
    elif option == 'd':
        result = driftscore(DATA_DIR, schedule)
    else:
        print("no action.")

if __name__ == '__main__':
    main()