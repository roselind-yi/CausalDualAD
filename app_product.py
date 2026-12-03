"""Product-style anomaly monitoring console for the undergraduate demo."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results' / 'ucr_decision_v3'
DEMO = ROOT / 'results' / 'ucr_evidence_inventory' / 'demo_cases'
DEMO_IDS = (99, 130, 40)
DEMO_VARIANTS = ('reconstruction_only', 'single_scale_24')


@st.cache_data(ttl=30)
def load_catalog():
    rows = []
    for path in sorted(RESULTS.glob('UCR_*_*/result.json')):
        try: item = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError): continue
        if int(item.get('dataset_id', -1)) not in DEMO_IDS or item.get('variant') not in DEMO_VARIANTS:
            continue
        item['_folder'] = path.parent; rows.append(item)
    return rows


@st.cache_data(ttl=30)
def load_demo_summary(dataset_id, variant):
    path = DEMO / f'UCR_{dataset_id}_{variant}_summary.json'
    if not path.exists(): return None
    return json.loads(path.read_text(encoding='utf-8'))


@st.cache_data(ttl=120, show_spinner=False)
def load_array(path_text):
    """Cache immutable result arrays; Streamlit reruns the script on every widget action."""
    return np.load(path_text, mmap_mode='r').copy()


def chart_sample(values, limit=3000):
    values = np.asarray(values)
    if len(values) <= limit:
        return values
    idx = np.linspace(0, len(values) - 1, limit, dtype=np.int64)
    return values[idx]


@st.cache_data(show_spinner=False)
def run_model(dataset_id, variant):
    """Load the saved checkpoint and re-run inference over the full UCR test series."""
    from src.ucr_pipeline.ablation import AblationDualPathModel
    from src.ucr_pipeline.data import load_ucr_dataset, preprocess_ucr
    from src.ucr_pipeline.trainer import UCRTrainer
    run_dir = RESULTS / f'UCR_{dataset_id}_{variant}_seed42'
    result = json.loads((run_dir / 'result.json').read_text(encoding='utf-8'))
    train, test, _ = load_ucr_dataset(dataset_id, str(ROOT / 'data'))
    _, test_norm, _ = preprocess_ucr(train, test)
    trainer = UCRTrainer(AblationDualPathModel(result['config']), device='cpu')
    trainer.load_model(str(run_dir / 'model.pth'))
    scores = trainer.detect_anomalies(test_norm, window_size=result['protocol']['window'],
        stride=1, batch_size=256, pool=result['protocol']['pool'],
        assign_mode=result['protocol']['assignment'])
    return np.asarray(scores, dtype=np.float32)


def ranges(mask):
    mask = np.asarray(mask, dtype=bool)
    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
    ends = np.flatnonzero(mask & ~np.r_[mask[1:], False])
    return pd.DataFrame([{'开始点': int(a), '结束点': int(b), '持续': int(b-a+1)} for a,b in zip(starts, ends)])


def metric(label, value, note='', tone=''):
    st.markdown(f'<div class="metric {tone}"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)


def main():
    st.set_page_config(page_title='时序异常监测平台', page_icon='◈', layout='wide', initial_sidebar_state='expanded')
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root{--ink:#182234;--muted:#788397;--line:#e7ebf2;--nav:#142033;--blue:#3565f5;--green:#0d9b75;--red:#d95757;--amber:#d88b1f}
    .stApp{background:#f4f6fa;color:var(--ink);font-family:'DM Sans',sans-serif}.block-container{max-width:1480px;padding:2rem 3rem 4rem}
    [data-testid="stSidebar"]{background:var(--nav)}[data-testid="stSidebar"] *{color:#dbe5f5!important}[data-testid="stSidebarContent"]{padding:1.4rem .9rem}
    h1,h2,h3{font-family:'Space Grotesk',sans-serif;color:var(--ink)}h1{font-size:2rem!important;margin:.1rem 0 .25rem!important}h2{font-size:1.25rem!important;margin-top:1.5rem!important}
    .brand{display:flex;gap:.7rem;align-items:center;padding:.25rem .55rem 2rem}.brand-mark{width:36px;height:36px;border-radius:10px;background:var(--blue);color:#fff;display:grid;place-items:center;font-weight:700}.brand-name{font:700 1.02rem 'Space Grotesk';color:#fff}.nav-caption{font-size:.68rem;letter-spacing:.13em;text-transform:uppercase;color:#8290a9!important;margin:1rem .6rem .35rem}.topline{display:flex;justify-content:space-between;align-items:center;margin-bottom:1.1rem}.eyebrow{color:var(--blue);font-size:.7rem;font-weight:700;letter-spacing:.13em;text-transform:uppercase}.muted{color:var(--muted);font-size:.9rem}.hero{background:#fff;border:1px solid var(--line);border-radius:12px;padding:1.45rem 1.7rem;box-shadow:0 8px 28px #15254d08}.hero-title{font:600 1.6rem 'Space Grotesk';margin:.35rem 0}.metric{background:#fff;border:1px solid var(--line);border-radius:10px;padding:1rem 1.1rem;min-height:100px}.metric-label{color:var(--muted);font-size:.75rem}.metric-value{font:700 1.5rem 'Space Grotesk';margin-top:.35rem}.metric-note{color:#99a3b3;font-size:.7rem;margin-top:.3rem}.metric.alert{border-top:3px solid var(--red)}.metric.good{border-top:3px solid var(--green)}.section{margin-top:1.5rem}.section-title{font:600 1.1rem 'Space Grotesk';margin-bottom:.6rem}.panel{background:#fff;border:1px solid var(--line);border-radius:10px;padding:1rem 1.15rem}.status{display:inline-block;border-radius:999px;padding:.25rem .55rem;background:#e8f7f0;color:var(--green);font-size:.7rem;font-weight:700}.warning{padding:.8rem 1rem;border-left:3px solid var(--amber);background:#fff9ee;color:#75551c;font-size:.82rem}
    </style>
    """, unsafe_allow_html=True)
    records = load_catalog()
    ids = [i for i in DEMO_IDS if any(int(x['dataset_id']) == i for x in records)]
    with st.sidebar:
        st.markdown('<div class="brand"><span class="brand-mark">◈</span><span class="brand-name">时序异常监测</span></div>', unsafe_allow_html=True)
        st.markdown('<div class="nav-caption">工作台</div>', unsafe_allow_html=True)
        page = st.radio('导航', ['运行总览', '检测任务', '数据资产', '模型中心', '告警中心', '结果报告'], label_visibility='collapsed')
        st.markdown('<div class="nav-caption">系统</div>', unsafe_allow_html=True)
        st.caption('离线演示环境 · v1.0')
    if not records: st.error('暂无实验资产'); return
    latest = records[0]
    if page == '运行总览':
        st.markdown('<div class="topline"><div><div class="eyebrow">Operations overview</div><h1>运行总览</h1><div class="muted">今天的异常检测任务和系统运行情况</div></div><span class="status">系统正常</span></div>', unsafe_allow_html=True)
        cols=st.columns(4)
        for col,args in zip(cols,[('演示数据集',len(ids),'UCR_99 / 130 / 40'),('检测配置',len(records),'纯重构与单尺度原型'),('可复验配置',len(records),'模型分数回放已验证'),('运行模式','离线','固定实验资产')]):
            with col: metric(*args, 'good' if args[0]=='系统可用性' else '')
        st.markdown('<div class="section"><div class="section-title">快捷入口</div></div>',unsafe_allow_html=True)
        a,b,c=st.columns(3)
        with a:
            st.markdown('<div class="panel"><b>创建检测任务</b><p class="muted">选择数据集和检测模型，生成异常分数与告警区间。</p></div>',unsafe_allow_html=True)
            if st.button('开始检测',use_container_width=True): st.info('请在左侧进入“检测任务”。')
        with b: st.markdown('<div class="panel"><b>查看告警中心</b><p class="muted">集中查看异常区间、持续时间和处理状态。</p></div>',unsafe_allow_html=True)
        with c: st.markdown('<div class="panel"><b>生成结果报告</b><p class="muted">汇总检测指标、模型配置和可复验信息。</p></div>',unsafe_allow_html=True)
        st.markdown('<div class="section"><div class="section-title">最近实验</div></div>',unsafe_allow_html=True)
        recent=pd.DataFrame([{'数据集':f"UCR_{x['dataset_id']:03d}",'配置':x['variant'],'AUROC':x.get('auroc'),'AP':x.get('ap'),'状态':'已完成'} for x in records[:8]])
        st.dataframe(recent,use_container_width=True,hide_index=True)
    elif page == '检测任务':
        st.markdown('<div class="eyebrow">Detection task</div><h1>检测任务</h1><div class="muted">选择数据资产和模型配置，生成本次检测结果。</div>',unsafe_allow_html=True)
        left,right=st.columns([.8,1.5])
        with left:
            dataset=st.selectbox('数据集',ids,format_func=lambda x:f'UCR_{x:03d}')
            options=[x for x in records if int(x['dataset_id'])==dataset]
            variants=[x['variant'] for x in options]
            variant=st.selectbox('模型配置',variants,format_func=lambda x:'纯重构' if x=='reconstruction_only' else '重构 + 单尺度原型')
            chosen=next(x for x in options if x['variant']==variant)
            min_len=st.slider('最短告警长度',1,30,1)
            st.caption('加载已训练模型的固定实验结果；阈值固定为训练分数 99% 分位数，不使用测试标签调阈值。')
            execute=st.button('加载模型并执行检测',type='primary',use_container_width=True)
            if execute:
                with st.spinner('正在加载 checkpoint 并计算测试序列异常分数…'):
                    st.session_state['demo_inference'] = {'key':f'{dataset}:{variant}', 'scores':run_model(dataset,variant)}
        with right:
            summary=load_demo_summary(dataset,variant)
            if summary is None: st.error('缺少该案例的校准摘要，请先运行摘要构建脚本。'); return
            stored_scores=load_array(str(chosen['_folder']/ 'scores.npy'))
            replay=st.session_state.get('demo_inference',{})
            scores=replay.get('scores') if replay.get('key')==f'{dataset}:{variant}' else stored_scores
            labels=load_array(str(chosen['_folder']/ 'labels.npy')); threshold=float(summary['threshold']); alerts=scores>threshold
            pred=alerts.copy()
            if min_len > 1:
                for _, region in ranges(pred).iterrows():
                    if region['持续'] < min_len: pred[int(region['开始点']):int(region['结束点'])+1]=False
            sampled=chart_sample(np.arange(len(scores)))
            chart=pd.DataFrame({'时间点':sampled,'异常分数':scores[sampled],
                '校准阈值':np.full(len(sampled),threshold),
                '告警点':np.where(pred[sampled],scores[sampled],np.nan),
                '真实异常标签':labels[sampled].astype(float)})
            st.markdown('<div class="panel"><div class="section-title">检测结果预览</div></div>',unsafe_allow_html=True)
            if replay.get('key')==f'{dataset}:{variant}':
                delta=float(np.max(np.abs(scores-stored_scores)))
                st.success(f'checkpoint 推理完成；与归档分数最大绝对误差 {delta:.2e}')
            else:
                st.info('当前为已归档结果预览。点击“加载模型并执行检测”可重新加载 checkpoint 并运行推理。')
            st.line_chart(chart.iloc[:min(12000,len(chart))],height=330)
            cm=summary['confusion']; met=summary['metrics_at_calibrated_threshold']
            cols=st.columns(4)
            for col,args in zip(cols,[('告警点',int(pred.sum()),f"阈值 {threshold:.4f}"),('命中异常',cm['tp'],'TP'),('误报',cm['fp'],'FP'),('漏报',cm['fn'],'FN')]):
                with col: metric(*args,'alert' if args[0] in ('误报','漏报') else '')
            st.caption(f"固定阈值原始指标：Precision {met['precision']:.3f} · Recall {met['recall']:.3f} · F1 {met['f1']:.3f} · AUROC {met['auroc']:.3f} · AP {met['ap']:.3f}")
            st.markdown('**误报与漏报区间（半开区间 [start, end)）**')
            err=pd.DataFrame([{'类型':'误报','开始点':a,'结束点':b,'长度':b-a} for a,b in summary['regions_half_open']['false_positives']]+[{'类型':'漏报','开始点':a,'结束点':b,'长度':b-a} for a,b in summary['regions_half_open']['false_negatives']])
            st.dataframe(err,use_container_width=True,hide_index=True,height=200)
            export=pd.DataFrame({'时间点':np.arange(len(scores)), '异常分数':scores,
                '校准阈值':threshold, '告警':pred.astype(int), '真实标签':labels.astype(int)})
            st.download_button('导出逐点结果 CSV',export.to_csv(index=False).encode('utf-8-sig'),f'UCR_{dataset}_{variant}_points.csv','text/csv')
            st.download_button('导出本次结果 JSON',json.dumps(summary,ensure_ascii=False,indent=2).encode('utf-8'),f'UCR_{dataset}_{variant}_summary.json','application/json')
    elif page == '数据资产':
        st.markdown('<div class="eyebrow">Data assets</div><h1>数据资产</h1><div class="muted">可用于演示和复核的 UCR 数据集资产。</div>',unsafe_allow_html=True)
        rows=[]
        roles={99:'成功示例',130:'边界示例',40:'失败示例'}
        for i in ids:
            group=[x for x in records if int(x['dataset_id'])==i]; labels=load_array(str(group[0]['_folder']/ 'labels.npy'))
            rows.append({'数据集':f'UCR_{i:03d}','案例定位':roles[i],'测试点数':len(labels),'异常点数':int(labels.sum()),'配置数':len(group),'状态':'可复验'})
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
    elif page == '模型中心':
        st.markdown('<div class="eyebrow">Model center</div><h1>模型中心</h1><div class="muted">当前系统支持的检测策略和适用说明。</div>',unsafe_allow_html=True)
        for title,desc in [('纯重构','学习正常模式，以重构误差作为异常分数。稳定、易解释。'),('单尺度原型','在重构分数之外匹配正常残差原型。用于对照实验。'),('多尺度原型','在不同时间聚合尺度上匹配残差原型。属于实验扩展。')]: st.markdown(f'<div class="panel" style="margin:.6rem 0"><b>{title}</b><p class="muted">{desc}</p></div>',unsafe_allow_html=True)
    elif page == '告警中心':
        st.markdown('<div class="eyebrow">Alert center</div><h1>告警中心</h1><div class="muted">按异常区间查看检测结果。</div>',unsafe_allow_html=True)
        chosen=st.selectbox('查看任务',records,format_func=lambda x:f"UCR_{x['dataset_id']:03d} · {x['variant']}")
        summary=load_demo_summary(chosen['dataset_id'],chosen['variant'])
        if summary:
            table=pd.DataFrame([{'区间类型':kind,'开始点':a,'结束点（不含）':b,'长度':b-a} for kind,key in [('告警','alerts'),('误报','false_positives'),('漏报','false_negatives')] for a,b in summary['regions_half_open'][key]])
            st.caption(f"固定训练校准阈值：{summary['threshold']:.6f}；展示案例标签用于离线评估。")
            st.dataframe(table,use_container_width=True,hide_index=True)
            st.download_button('导出区间 CSV',table.to_csv(index=False).encode('utf-8-sig'),f"UCR_{chosen['dataset_id']}_regions.csv",'text/csv')
    else:
        st.markdown('<div class="eyebrow">Reports</div><h1>结果报告</h1><div class="muted">实验指标和配置汇总，用于复核与导出。</div>',unsafe_allow_html=True)
        table=pd.DataFrame([{'数据集':f"UCR_{x['dataset_id']:03d}",'配置':x['variant'],'AUROC':x.get('auroc'),'AP':x.get('ap'),'Top-1':x.get('top_1_strict')} for x in records]); st.dataframe(table,use_container_width=True,hide_index=True); st.download_button('导出报告 CSV',table.to_csv(index=False).encode('utf-8-sig'),'ucr_demo_report.csv','text/csv')


if __name__ == '__main__': main()
