"""Local EEG replay dashboard comparing CNN and Random Forest on real EDF data."""
from pathlib import Path
import json
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'vendor'))

import joblib
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from pipeline import (CHANNELS, FS, OUT, alert_episodes, decisions, extract_features,
                      interpolate, load_record, missing_mask, normalize)

st.set_page_config(page_title='EEG Signal Lab', page_icon='🧠', layout='wide')
st.markdown('''<style>
.stApp {background:#0b1220;color:#e5eefb}
[data-testid="stSidebar"] {background:#111e32}
h1,h2,h3 {font-family: sans-serif}
[data-testid="stMetric"] {background:#142238;padding:16px;border-radius:12px}
</style>''', unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return joblib.load(OUT / 'feature_classifier.joblib')


@st.cache_resource
def get_cnn():
    from cnn_model import load_cnn
    network, _ = load_cnn(OUT / 'seizure_classifier.pt')
    return network


@st.cache_data(max_entries=3)
def get_signal(record):
    return load_record(record)


@st.cache_data
def get_probabilities(record, condition, level, detector):
    model = get_model()
    windows, _, _ = get_signal(record)
    normalized = normalize(windows, model)
    if condition != 'Clean':
        mask = missing_mask(normalized.shape, level / 100)
        if condition == 'Interpolated':
            normalized = interpolate(normalized, mask)
        else:
            normalized[mask] = 0
    if detector == 'CNN':
        from cnn_model import predict_cnn
        return predict_cnn(get_cnn(), normalized)
    return model['classifier'].predict_proba(extract_features(normalized))[:, 1]


st.title('EEG Signal Lab')
st.caption('Multi-channel EEG reconstruction and seizure detection · CHB-MIT research prototype')
if not (OUT / 'results.json').exists():
    st.info('Run python pipeline.py first to prepare the model and results.')
    st.stop()

results = json.loads((OUT / 'results.json').read_text())
with st.sidebar:
    st.header('Recording controls')
    detectors = ['CNN', 'Random Forest'] if (OUT / 'cnn_results.json').exists() else ['Random Forest']
    detector = st.selectbox('Detection model', detectors)
    record = st.selectbox('Patient recording', [r['record'] for r in results['records']], index=1)
    condition = st.selectbox('Signal condition', ['Clean', 'Interpolated', 'Zero filled'])
    level = st.select_slider('Missing samples per channel', options=[10, 20, 30, 50], value=20)
    shown_channels = st.multiselect('Channels to display', CHANNELS, default=CHANNELS[:6])
    speed = st.select_slider('Replay speed', options=[1, 2, 5, 10], value=5)
    st.caption('One-second buffering permits interpolation between observed samples. Long electrode failures need a different reconstruction method.')

windows, labels, intervals = get_signal(record)
model = get_model()
if detector == 'CNN':
    results = json.loads((OUT / 'cnn_results.json').read_text())
probabilities = get_probabilities(record, condition, level, detector)
votes, alerts = decisions(probabilities)
info = next(r for r in results['records'] if r['record'] == record)
scenario_name = {'Clean': 'clean', 'Interpolated': 'interpolated', 'Zero filled': 'zero_filled'}[condition]
scenario = next(s for s in info['scenarios'] if s['condition'] == scenario_name and
                (scenario_name == 'clean' or s['dropout'] == level / 100))

signature = (record, condition, level, detector)
if 'pending_position' in st.session_state:
    st.session_state.position = st.session_state.pop('pending_position')
if st.session_state.get('signature') != signature:
    st.session_state.signature = signature
    st.session_state.position = max(5, intervals[0][0] - 10)
    st.session_state.playing = False

top = st.columns([1, 1, 2, 6])
if top[0].button('Pause' if st.session_state.playing else 'Play', width='stretch'):
    st.session_state.playing = not st.session_state.playing
if top[1].button('Reset', width='stretch'):
    st.session_state.position = 5
    st.session_state.playing = False
if top[2].button('Jump near seizure', width='stretch'):
    st.session_state.position = max(5, intervals[0][0] - 10)
    st.session_state.playing = False
with top[3]:
    position = st.slider('Recording time in seconds', 5, len(windows), key='position')

metrics = st.columns(4)
metrics[0].metric('Seizure probability', f'{probabilities[position - 1]:.1%}')
metrics[1].metric('Positive votes / last 5', f'{votes[position - 1]} / 5')
metrics[2].metric('Annotated seizure now', 'Yes' if labels[position - 1] else 'No')
metrics[3].metric('Recording split', 'Held-out patient' if info['split'] == 'held_out_patient' else 'Validation')
if alerts[position - 1]:
    st.error('Seizure alert · at least 3 of the last 5 windows were positive')
else:
    st.info('Monitoring · alert threshold is 3 positive windows out of 5')

trace_col, probability_col = st.columns([3, 1])
first = max(0, position - 10)
normalized = normalize(windows[first:position], model)
# Generate the same deterministic mask as the full-record evaluation.
mask = missing_mask(windows.shape, level / 100)[first:position]
filled = interpolate(normalized, mask) if condition == 'Interpolated' else normalized.copy()
if condition == 'Zero filled':
    filled[mask] = 0
physical = filled * model['scale'][None, :, None] + model['mean'][None, :, None]
indices = [CHANNELS.index(ch) for ch in shown_channels]
with trace_col:
    if indices:
        fig = make_subplots(rows=len(indices), cols=1, shared_xaxes=True, vertical_spacing=.025,
                            subplot_titles=shown_channels)
        times = np.arange(first * FS, position * FS) / FS
        for row, ch in enumerate(indices, 1):
            reference = windows[first:position, ch, :].reshape(-1)
            actual = physical[:, ch, :].reshape(-1)
            dropped = mask[:, ch, :].reshape(-1)
            fig.add_trace(go.Scattergl(x=times, y=reference, line=dict(color='#63809d', width=1),
                                      name='Reference', showlegend=row == 1), row=row, col=1)
            if condition != 'Clean':
                fig.add_trace(go.Scattergl(x=times, y=np.where(dropped, actual, np.nan),
                                          line=dict(color='#35d6a3' if condition == 'Interpolated' else '#fb7185', width=2),
                                          name=condition, showlegend=row == 1), row=row, col=1)
        fig.update_layout(height=max(330, len(indices) * 115), template='plotly_dark',
                          paper_bgcolor='#0b1220', plot_bgcolor='#111e32', margin=dict(l=20,r=10,t=30,b=30),
                          legend=dict(orientation='h', y=1.06))
        fig.update_xaxes(title_text='Recording time (seconds)', row=len(indices), col=1)
        st.plotly_chart(fig, width='stretch')
        st.caption('Amplitude in µV. Grey shows the filtered reference. Colored segments show the simulated gaps after filling.')
    else:
        st.info('Select a channel in the sidebar to display its waveform.')
with probability_col:
    gauge = go.Figure(go.Indicator(mode='gauge+number', value=100 * probabilities[position-1],
                                 number={'suffix':'%'}, gauge={'axis':{'range':[0,100]},
                                 'bar':{'color':'#35d6a3'}, 'threshold':{'value':50,'line':{'color':'#fb7185','width':3}}}))
    gauge.update_layout(height=240, template='plotly_dark', paper_bgcolor='#0b1220', margin=dict(l=25,r=25,t=20,b=20))
    st.plotly_chart(gauge, width='stretch')
    st.write('Last five window decisions')
    st.write(' '.join('🟥' if p >= .5 else '🟦' for p in probabilities[position-5:position]))
    st.caption('Red indicates a positive window. Blue indicates a negative window.')
    st.write(f"Annotated seizure interval · {intervals[0][0]}–{intervals[0][1]} seconds")

timeline = go.Figure()
timeline.add_trace(go.Scatter(x=np.arange(position) + 1, y=probabilities[:position],
                            name='Probability', line=dict(color='#55b9ff')))
timeline.add_trace(go.Scatter(x=np.arange(position) + 1, y=alerts[:position].astype(float),
                            name='Voted alert', line=dict(color='#fb7185', shape='hv')))
for start, end in intervals:
    timeline.add_vrect(x0=start, x1=end, fillcolor='#fbbf24', opacity=.15, line_width=0)
timeline.update_layout(height=230, template='plotly_dark', paper_bgcolor='#0b1220', plot_bgcolor='#111e32',
                       xaxis_title='Recording time (seconds)', yaxis_title='Probability / alert',
                       margin=dict(t=15,b=35), legend=dict(orientation='h'))
timeline.update_xaxes(range=[0, len(windows)])
st.plotly_chart(timeline, width='stretch')
st.caption('Yellow marks the expert seizure annotation. The plotted history ends at the selected replay time.')

tabs = st.tabs(['Measured results', 'Alert log', 'Method'])
with tabs[0]:
    cells = st.columns(4)
    cells[0].metric('Window F1', f"{scenario['f1']:.3f}")
    cells[1].metric('Seizures detected', f"{scenario['detected_events']} / {scenario['events']}")
    cells[2].metric('False alerts / background hour', f"{scenario['false_alarms_per_hour']:.2f}")
    latency = scenario['mean_latency_seconds']
    cells[3].metric('Mean detection latency', f'{latency:.1f} s' if latency is not None else 'No detection')
    st.caption('Metrics cover this complete recording. Small-subset results support a prototype demonstration. Probabilities are model scores without clinical calibration.')
    st.dataframe([{k: s[k] for k in ['condition','dropout','f1','roc_auc','detected_events',
                                   'false_alarms_per_hour','mean_latency_seconds','mse','mae']}
                  for s in info['scenarios']], width='stretch')
    metrics_file = 'cnn_metrics.csv' if detector == 'CNN' else 'metrics.csv'
    st.download_button('Download selected model metrics', (OUT / metrics_file).read_bytes(), metrics_file, 'text/csv')
with tabs[1]:
    entries = [dict(alert_time_seconds=int(a + 1), duration_seconds=int(min(b, position) - a))
               for a, b in alert_episodes(alerts[:position])]
    if entries:
        st.dataframe(entries, width='stretch')
    else:
        st.write('No alert episodes in the displayed history.')
with tabs[2]:
    st.write('40 Hz causal low-pass filter → training-derived channel normalization → 1-second windows → simulated gaps → temporal interpolation → CNN or feature-based Random Forest → 3-of-5 vote.')
    st.write('CNN learns temporal patterns directly from the 18-channel waveform. It uses two convolution layers, pooling, a dense output and sigmoid probability. Random Forest uses 144 hand-engineered features.')
    st.write('Training uses chb01_03 and chb01_04. Validation uses chb01_15. The held-out patient recordings are chb03_01 and chb03_02. All thresholds were fixed before evaluation.')
    st.write('Interpolation is a simple baseline for short gaps with observed endpoints. E2GAN, long electrode failure reconstruction and full LOPO remain future work.')
    st.link_button('Official CHB-MIT source', 'https://physionet.org/content/chbmit/1.0.0/')

if st.session_state.playing and position < len(windows):
    time.sleep(1 / speed)
    # Set the widget value before its creation on the next rerun.
    st.session_state.pending_position = position + 1
    st.rerun()
elif st.session_state.playing:
    st.session_state.playing = False
