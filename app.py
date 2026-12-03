"""CausalDualAD 实验审阅工作台。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


@st.cache_data(ttl=10)
def find_results():
    records = []
    for path in RESULTS.rglob("*.json"):
        if (path.parent / "INVALIDATED.md").exists():
            continue
        if path.name.startswith("summary") or path.name in {"config.json", "scaler.json", "model.json"}:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and data.get("dataset") and data.get("scan") and data.get("clean_metrics"):
            records.append((str(path.relative_to(ROOT)), data))
    return sorted(records, key=lambda item: item[0])


def _metric_table(data):
    rows = []
    for row in data.get("scan", []):
        metrics = row.get("metrics", {})
        rows.append({"干预": row.get("intervention", "—"), "强度": row.get("strength", 0), "AUROC": metrics.get("auroc"), "AP": metrics.get("auprc"), "AUROC 变化": -row.get("auroc_drop", 0.0), "AP 变化": -row.get("auprc_drop", 0.0)})
    return pd.DataFrame(rows)


def _score_path(result_path, data, row):
    artifact = data.get("protocol", {}).get("artifact_dir")
    filename = row.get("scores_file")
    if not artifact or not filename:
        return None
    path = ROOT / Path(result_path).parent / artifact / filename
    return path if path.exists() else None


def _inject_style():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root { --ink:#172033; --muted:#697386; --blue:#5268f5; --line:rgba(35,48,75,.09); }
    .stApp { background:radial-gradient(circle at 88% -8%,#e9e9ff 0,transparent 31%),linear-gradient(135deg,#f7f8fc 0%,#eef1f8 100%); color:var(--ink); font-family:'DM Sans',-apple-system,BlinkMacSystemFont,sans-serif; }
    [data-testid="stHeader"] { background:transparent; }
    [data-testid="stSidebar"] { background:rgba(249,250,253,.82); border-right:1px solid var(--line); backdrop-filter:blur(24px); }
    [data-testid="stSidebarContent"] { padding:2rem 1.1rem; }
    .block-container { max-width:1400px; padding:2.3rem 3rem 4rem; }
    h1,h2,h3 { font-family:'Space Grotesk',sans-serif; color:var(--ink); letter-spacing:-.035em; }
    h1 { font-size:2.35rem!important; margin-bottom:.2rem!important; }
    h2 { font-size:1.35rem!important; margin-top:1.5rem!important; }
    .eyebrow { color:var(--blue); font-size:.75rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; margin-bottom:.5rem; }
    .subtitle { color:var(--muted); font-size:1rem; margin-bottom:1.8rem; }
    .brand { padding:0 .65rem 2.2rem; }
    .brand-mark { width:38px;height:38px;border-radius:13px;display:inline-flex;align-items:center;justify-content:center;background:linear-gradient(135deg,#596df8,#966fe9);color:white;font-weight:700;box-shadow:0 9px 20px rgba(87,105,246,.28);margin-right:10px; }
    .brand-name { font-family:'Space Grotesk';font-size:1.04rem;font-weight:700;vertical-align:middle; }
    .side-label { color:#a0a8b8;font-size:.68rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase;padding:0 .7rem;margin:1rem 0 .55rem; }
    .side-note { margin:2rem .7rem 0;padding:1rem;border:1px solid var(--line);border-radius:16px;background:rgba(255,255,255,.55);color:var(--muted);font-size:.78rem;line-height:1.55; }
    .hero { padding:1.75rem 1.9rem; border:1px solid rgba(255,255,255,.85); border-radius:25px; background:linear-gradient(120deg,rgba(255,255,255,.8),rgba(246,245,255,.62)); box-shadow:0 18px 45px rgba(45,54,83,.08); margin-bottom:1.6rem; }
    .hero-chip { display:inline-block;padding:.34rem .68rem;border-radius:99px;background:#e9ecff;color:#5365dc;font-size:.72rem;font-weight:700;margin-bottom:.8rem; }
    .card { background:rgba(255,255,255,.72); border:1px solid rgba(255,255,255,.9); border-radius:20px; padding:1.15rem 1.25rem; box-shadow:0 10px 30px rgba(50,62,95,.055); }
    .metric-label { color:var(--muted);font-size:.78rem;font-weight:600;margin-bottom:.55rem; }
    .metric-value { color:var(--ink);font-family:'Space Grotesk';font-size:1.45rem;font-weight:700; }
    .metric-help { color:#9aa3b4;font-size:.72rem;margin-top:.3rem; }
    .section-kicker { color:#8d96aa;font-size:.72rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;margin:1.7rem 0 .6rem; }
    .stButton > button, .stDownloadButton > button { border-radius:11px;border:1px solid var(--line);background:rgba(255,255,255,.76);color:var(--ink);font-weight:600; }
    .stButton > button:hover, .stDownloadButton > button:hover { border-color:#9ba8ff;color:#5365dc;background:white; }
    div[data-baseweb="select"] > div { border-radius:11px;background:rgba(255,255,255,.8);border-color:var(--line); }
    [data-testid="stDataFrame"] { border-radius:16px; overflow:hidden; border:1px solid var(--line); }
    .stTabs [data-baseweb="tab-list"] { gap:1.5rem; border-bottom:1px solid var(--line); }
    .stTabs [data-baseweb="tab"] { color:#8b94a7; padding:.75rem 0; }
    .stTabs [aria-selected="true"] { color:var(--blue); }
    </style>
    """, unsafe_allow_html=True)


def _card(label, value, help_text=""):
    st.markdown(f'<div class="card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-help">{help_text}</div></div>', unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="CausalDualAD · 实验工作台", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
    _inject_style()
    with st.sidebar:
        st.markdown('<div class="brand"><span class="brand-mark">◈</span><span class="brand-name">CausalDualAD</span></div>', unsafe_allow_html=True)
        st.markdown('<div class="side-label">Workspace</div>', unsafe_allow_html=True)
        st.markdown("**实验审阅**")
        st.markdown("模型资产")
        st.markdown("稳健性扫描")
        st.markdown('<div class="side-note">本地实验工作台<br>用于查看模型表现、干预响应与逐点异常分数。</div>', unsafe_allow_html=True)
    records = find_results()
    st.markdown('<div class="eyebrow">Research workspace · v0.1</div>', unsafe_allow_html=True)
    st.title("实验审阅工作台")
    st.markdown('<div class="subtitle">把模型表现、干预响应和异常定位，放在一个清晰的视图里。</div>', unsafe_allow_html=True)
    if not records:
        st.markdown('<div class="hero"><span class="hero-chip">No experiment yet</span><h2>还没有可展示的实验资产</h2><p>请先运行一个实验入口，结果 JSON 会自动出现在这里。</p></div>', unsafe_allow_html=True)
        return
    labels = [f"{data.get('dataset')} · {data.get('model', data.get('training', 'experiment'))} · {path}" for path, data in records]
    selected = st.selectbox("当前实验", range(len(records)), format_func=lambda index: labels[index], label_visibility="collapsed")
    result_path, data = records[selected]
    clean = data["clean_metrics"]
    protocol = data.get("protocol", {})
    st.markdown(f'<div class="hero"><span class="hero-chip">Selected experiment</span><h2>{data.get("dataset", "未命名数据集")}</h2><p>当前查看 <b>{data.get("model", data.get("training", "experiment"))}</b> 的干预扫描结果。实验文件：{result_path}</p></div>', unsafe_allow_html=True)
    cols = st.columns(5)
    for col, label, value, help_text in zip(cols, ["数据集", "通道数", "Clean AUROC", "Clean AP", "异常点"], [data.get("dataset", "—"), data.get("data", {}).get("n_features", "—"), f"{clean.get('auroc', 0):.4f}", f"{clean.get('auprc', 0):.4f}", data.get("data", {}).get("test_anomaly_count", "—")], ["当前实验", "输入变量", "未干预基线", "未干预基线", "测试集标签"]):
        with col: _card(label, value, help_text)
    tab1, tab2, tab4, tab3 = st.tabs(["概览", "逐点分数", "实验对比", "实验资产"])
    table = _metric_table(data)
    with tab1:
        st.markdown('<div class="section-kicker">Robustness scan</div>', unsafe_allow_html=True)
        st.subheader("干预响应")
        if table.empty: st.info("当前实验没有干预扫描记录。")
        else:
            left, right = st.columns([1.35, 1])
            with left: st.line_chart(table, x="强度", y=["AUROC", "AP"], color="干预", height=330)
            with right:
                st.dataframe(table, use_container_width=True, hide_index=True, height=280)
                st.download_button("下载干预指标 CSV", table.to_csv(index=False).encode("utf-8-sig"), file_name=f"{data.get('dataset')}_intervention_metrics.csv", mime="text/csv")
    with tab2:
        st.markdown('<div class="section-kicker">Point-level diagnostics</div>', unsafe_allow_html=True)
        score_rows = data.get("scan", [])
        if score_rows:
            row_index = st.selectbox("选择分数序列", range(len(score_rows)), format_func=lambda index: f"{score_rows[index].get('intervention')} · r={score_rows[index].get('strength')}")
            row = score_rows[row_index]; path = _score_path(result_path, data, row)
            if path is None: st.info("该结果只保存了指标，没有逐点分数文件。")
            else:
                scores = np.load(path); labels_path = path.parent / "labels.npy"; labels_array = np.load(labels_path) if labels_path.exists() else np.full(len(scores), np.nan); n = min(len(scores), len(labels_array)); chart = pd.DataFrame({"异常分数": scores[:n], "真实标签": labels_array[:n]})
                st.line_chart(chart, height=380)
                st.download_button("下载逐点分数 CSV", chart.to_csv(index=False).encode("utf-8"), file_name=f"{data.get('dataset')}_{row.get('intervention')}_{row.get('strength')}.csv", mime="text/csv")
        else: st.info("当前实验没有逐点分数。")
    with tab4:
        st.info("主结果是开发片段：训练 [0,3000)，测试 [3000,6000)，不能外推为全量性能。固定额外片段 [6000,9000)、[9000,12000) 已完成；SMAP 两段为单类别，MSL 两段提供补充指标。均值基线是确定性计算，多 seed 不代表独立训练；消融当前以 seed42 为主。旧消融已作废，仅展示完成的 v3 结果。")
        st.markdown('<div class="section-kicker">Formal evidence</div>', unsafe_allow_html=True)
        st.subheader("主模型、基线与消融")
        formal_path = RESULTS / "catalog" / "formal_comparison.csv"
        seed_path = RESULTS / "catalog" / "dualpath_seed_summary.csv"
        if formal_path.exists():
            formal = pd.read_csv(formal_path)
            st.dataframe(formal, use_container_width=True, hide_index=True)
            st.download_button("下载正式对比 CSV", formal.to_csv(index=False).encode("utf-8-sig"), file_name="formal_comparison.csv", mime="text/csv")
        else:
            st.info("正式对比表尚未生成。")
        if seed_path.exists():
            st.markdown('<div class="section-kicker">Multi-seed stability</div>', unsafe_allow_html=True)
            seed_summary = pd.read_csv(seed_path)
            seed_summary = seed_summary[seed_summary["n_seeds"] >= 3]
            st.dataframe(seed_summary, use_container_width=True, hide_index=True)
            st.download_button("下载多 seed 汇总 CSV", seed_summary.to_csv(index=False).encode("utf-8-sig"), file_name="dualpath_seed_summary.csv", mime="text/csv")
        ablation_path = RESULTS / "catalog" / "ablation_seed_summary.csv"
        if ablation_path.exists():
            st.markdown('<div class="section-kicker">Ablation stability</div>', unsafe_allow_html=True)
            ablation_summary = pd.read_csv(ablation_path)
            st.dataframe(ablation_summary, use_container_width=True, hide_index=True)
            st.download_button("下载消融三 seed 汇总 CSV", ablation_summary.to_csv(index=False).encode("utf-8-sig"), file_name="ablation_seed_summary.csv", mime="text/csv")
        supplementary = RESULTS / "supplementary_segments_v1"
        if (supplementary / "segment_metrics.csv").exists():
            st.subheader("固定额外片段验证")
            complete = (supplementary / "completion.json").exists()
            st.caption("已完成" if complete else "运行中：当前表格为部分结果")
            st.info("使用原模型和训练标准化参数，固定评估 [6000,9000)、[9000,12000)，未重新训练。单一类别片段不报告 AUROC/AP；补充验证不能替代全量数据集或独立最终测试。")
            segments = pd.read_csv(supplementary / "segment_metrics.csv")
            st.dataframe(segments, use_container_width=True, hide_index=True)
            st.download_button("下载额外片段 CSV", segments.to_csv(index=False).encode("utf-8-sig"), file_name="supplementary_segments.csv", mime="text/csv")
    with tab3:
        st.markdown('<div class="section-kicker">Reproducibility</div>', unsafe_allow_html=True)
        st.subheader("协议与数据范围")
        st.json({"path": result_path, "protocol": protocol, "data": data.get("data", {})})
        st.download_button("下载实验 JSON", json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"), file_name=Path(result_path).name, mime="application/json")


if __name__ == "__main__":
    from app_product import main as product_main
    product_main()
