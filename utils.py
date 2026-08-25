import re
import os
from datetime import datetime, date, timedelta
import ipaddress
from urllib.parse import urlparse, parse_qs, unquote
import pandas as pd
import numpy as np
import joblib
from scipy import sparse
from scipy.linalg import sqrtm
from scipy.sparse import hstack
from tokenizers import Tokenizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

def parse_access_log(file_path, year=2025, debug_bad_lines=False):
    """
    解析檔案每行格式像:
    Aug 1 00:00:00 136.243.228.177 URL: https://... <not blocked>
    轉成 DataFrame: columns = ['time', 'ip', 'url', 'is_attack']
    """
    #enc, method = detect_encoding_by_try(file_path)
    #print(f"使用編碼: {enc} (method: {method})")

    # Regex：捕捉日期、IP、URL、標籤
    pattern = re.compile(
        r'^(?P<date>\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\s+'
        r'(?P<ip>\d{1,3}(?:\.\d{1,3}){3})\s+'
        r'URL:\s*(?P<url>\S+)\s+'
        r'(?P<label><blocked>|<not blocked>)',
        flags=re.IGNORECASE
    )

    rows = []
    bad_lines = []

    with open(file_path, "r", encoding='utf-8', errors="replace") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            m = pattern.search(line)
            if not m:
                bad_lines.append((lineno, line))
                continue

            date_str = m.group("date")  # e.g. "Aug 1 00:00:00"
            ip = m.group("ip")
            url = m.group("url")
            label = m.group("label").lower()

            # 轉 datetime：若沒有 year，補上你給的 year 參數
            # 使用 "%b %d %H:%M:%S %Y" 解析英文縮寫月份
            try:
                dt = datetime.strptime(f"{date_str} {year}", "%b %d %H:%M:%S %Y")
            except ValueError:
                # 若因為 day 欄位帶零或其他變形，嘗試去掉多餘空白再解析
                try:
                    normalized = " ".join(date_str.split())
                    dt = datetime.strptime(f"{normalized} {year}", "%b %d %H:%M:%S %Y")
                except Exception:
                    bad_lines.append((lineno, line))
                    continue

            is_attack = 1 if label == "<blocked>" else 0

            rows.append({
                "time": dt,
                "ip": ip,
                "url": url,
                "is_attack": is_attack,
                "raw_line_no": lineno
            })

    df = pd.DataFrame(rows, columns=["time", "ip", "url", "is_attack", "raw_line_no"])

    return df, bad_lines

def parse_scanner_log(file_path, year=2025, encoding="utf-8"):
    """
    解析格式如下的 log:
    Aug 1 00:00:03 "APPFW_POLICY_HIT_BUILTIN REQ_SCANNER - 140.113.220.134 POST isipr.nycu.edu.tw /xmlrpc.php Referer: ... <blocked>"
    """
    pattern = re.compile(
        r'^(?P<date>\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}).*?'
        r'(?P<ip>\d{1,3}(?:\.\d{1,3}){3}).*?'
        r'(?P<hostname>[a-zA-Z0-9\.\-]+)\s+'
        r'(?P<path>/\S+).*?'
        r'(?P<label><blocked>|<not blocked>)',
        flags=re.IGNORECASE
    )

    rows = []
    with open(file_path, "r", encoding=encoding, errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            m = pattern.search(line)
            if not m:
                continue

            date_str = m.group("date")
            ip = m.group("ip")
            hostname = m.group("hostname")
            path = m.group("path")
            label = m.group("label").lower()

            try:
                dt = datetime.strptime(f"{date_str} {year}", "%b %d %H:%M:%S %Y")
            except Exception:
                continue

            is_attack = 1 if label == "<blocked>" else 0

            rows.append({
                "time": dt,
                "ip": ip,
                "url": "https://" + hostname + path,
                "full_path": path,
                "is_attack": is_attack,
                "raw_line_no": lineno
            })

    df_scn = pd.DataFrame(rows, columns=["time", "ip", "url", "is_attack", "raw_line_no"])
    
    return df_scn

def safe_parse_url_2(url):
    """
    傳回 (hostname, full_path, query_string, path_query)
    若解析失敗則回傳空值。
    """
    if not url or not isinstance(url, str):
        return "", "", "", ""
    s = url.strip()
    if "://" not in s:
        s = "http://" + s
    try:
        p = urlparse(s)
    except Exception:
        return "", "", "", ""
    hostname = p.hostname or ""
    full_path = p.path or ""
    full_path = unquote(full_path)
    query_string = p.query or ""
    query_string = unquote(query_string)

    path_query = full_path + query_string

    return hostname, full_path, query_string, path_query

def expand_url_columns_2(df, url_col="url"):
    out = df.copy()
    parsed = out[url_col].apply(safe_parse_url_2)

    out["hostname"] = parsed.apply(lambda t: t[0])
    out["full_path"] = parsed.apply(lambda t: t[1])
    out["query"] = parsed.apply(lambda t: t[2])
    out["path_query"] = parsed.apply(lambda t: t[3])

    return out

def path_extract(path):
    return [
        path.count('.'), path.count('-'), path.count('_'), path.count('/'),
        path.count('?'), path.count('='), path.count('@'), path.count('&'),
        path.count('!'), path.count(' '), path.count('~'), path.count(','),
        path.count('+'), path.count('*'), path.count('#'), path.count('$'),
        path.count('%'), len(path)
    ]

def query_extract(query):
    return [
        query.count('.'), query.count('-'), query.count('_'), query.count('/'),
        query.count('?'), query.count('='), query.count('@'), query.count('&'),
        query.count('!'), query.count(' '), query.count('~'), query.count(','),
        query.count('+'), query.count('*'), query.count('#'), query.count('$'),
        query.count('%'), len(query)
    ]

def BPE_encode(url_list, tokenizer_path=""):
    if os.path.exists(tokenizer_path):
        tokenizer_obj = Tokenizer.from_file(tokenizer_path)
    else:
        raise FileNotFoundError(f"找不到 Tokenizer 檔案: {tokenizer_path}")

    bpe_strings = []
    for u in url_list:
        # 確保有處理 Unquote 解碼
        decoded_url = unquote(u)
        tokens = tokenizer_obj.encode(decoded_url).tokens
        bpe_strings.append(" ".join(tokens))
    
    return bpe_strings

def tfidf_transfer(bpe_strings, vectorizer_path=""):
    if os.path.exists(vectorizer_path):
        vectorizer = joblib.load(vectorizer_path)
        X_tfidf = vectorizer.transform(bpe_strings).toarray()
        return X_tfidf
    else:
        raise FileNotFoundError(f"找不到 TF-IDF Vectorizer 檔案: {vectorizer_path}")

def shannon_entropy_from_series(s: pd.Series, base: float = 2.0) -> float:
    """
    傳入 pd.Series（如 ip 列表），回傳 Shannon entropy（以 base 為底）。
    若 series 為空或只有一種值，回傳 0.0。
    """
    if s.size == 0:
        return 0.0
    vc = s.value_counts(normalize=True)
    
    p = vc.values
    # entropy = - sum p * log_b(p)
    return -np.sum(p * np.log(p)) / np.log(base)

def evaluate_binary_attack(y_true, y_pred):
    results = {}

    results["accuracy"] = accuracy_score(y_true, y_pred)

    results["precision_attack"] = precision_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )
    results["recall_attack"] = recall_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )
    results["f1_attack"] = f1_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )
    results["support_attack"] = int((y_true == 1).sum())

    return results

def calculate_fi(X, model, delta=0.1):
    N, d = X.shape
    I = np.zeros(d)

    for i in range(d):
        # 建立擾動後的副本 X_perturbed 
        X_delta_i = X.copy()
        
        # 施加受控擾動 delta 
        feature_std = np.std(X[:, i])
        feature_delta = delta * feature_std

        X_delta_i[:, i] += feature_delta
        
        # 計算擾動前後預測結果的偏移量 (Deviation) 
        orig_pred = model.predict(X)
        pert_pred = model.predict(X_delta_i)
        
        # 計算偏移的平均值 
        deviation = np.mean(np.abs(pert_pred != orig_pred))
        I[i] = deviation
        
    # 回傳特徵重要性向量
    return I

def calculate_fdds(arr_baseline, arr_current):
    """
    使用完整協方差矩陣運算，並拆解回個別特徵
    """
    # 0. 向量標準化
    scaler = StandardScaler()
    b = scaler.fit_transform(arr_baseline)
    c = scaler.transform(arr_current)
    
    # 1. 計算均值向量
    mu_b = np.mean(b, axis=0)
    mu_w = np.mean(c, axis=0)
    
    # 2. 計算協方差矩陣 (rowvar=False 代表每一行是一個樣本)
    sigma_b = np.cov(b, rowvar=False)
    sigma_w = np.cov(c, rowvar=False)
    
    # 3. 均值位移分量 (d,)
    mean_shift_per_feat = (mu_b - mu_w) ** 2
    
    # 4. 矩陣跡項拆解 (Trace Term Decomposition)
    # 計算 sqrt(Sigma_b * Sigma_w)
    product = sigma_b @ sigma_w
    sqrt_product = sqrtm(product)
    
    # 提取對角線元素以還原到個別特徵 (d,)
    # 公式分量: Sigma_b_ii + Sigma_w_ii - 2 * sqrt_product_ii
    trace_matrix_inside = sigma_b + sigma_w - 2 * sqrt_product
    cov_shift_per_feat = np.diag(trace_matrix_inside).real
    
    return mean_shift_per_feat + cov_shift_per_feat