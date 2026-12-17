"""Run with: streamlit run app.py"""
from pathlib import Path
import pandas as pd
import streamlit as st
from tempra.cli import infer, load_model
from tempra.data import synthetic

st.set_page_config(page_title='TEMPRA | Failure intelligence', page_icon='📊', layout='wide')
st.title('TEMPRA')
st.caption('Temporal resource patterns + task events → failure risk → operator decision support')
st.warning('Synthetic portfolio demo. Recommendations are illustrative and never executed.')
path = st.sidebar.text_input('Checkpoint path', 'runs/demo/model.pt')
if not Path(path).is_file():
    st.info('Train first: python -m tempra.cli train --output runs/demo')
    st.stop()
model, checkpoint = load_model(path)
if checkpoint['source'] != 'synthetic':
    st.error('This sample dashboard is for synthetic checkpoints. Use the CLI for prepared trace windows.')
    st.stop()
case = st.sidebar.slider('Synthetic task', 0, 99, 7)
data = synthetic(n=100, steps=checkpoint['steps'], seed=17)
x, e = data['resources'][case], data['events'][case]
result = infer(model, checkpoint, x, e)
a, b, c = st.columns(3)
a.metric('Estimated failure probability', f"{result['probability']:.1%}")
b.metric('Classification', 'Failure' if result['predicted_failure'] else 'No failure')
c.metric('Synthetic outcome', 'Failure' if data['labels'][case] else 'No failure')
st.subheader(result['policy']['recommendation'])
st.caption('Risk bands are independent of the validation-selected binary classification threshold. '
           'Scores have not been calibrated for production; task risk alone cannot establish node failure.')
left, right = st.columns([2, 1])
with left:
    st.subheader('Resource history')
    st.line_chart(pd.DataFrame(x, columns=['CPU', 'Memory']))
with right:
    st.subheader('Temporal attention')
    st.bar_chart(pd.DataFrame({'Attention weight': result['attention']}))
st.caption('Attention shows model weighting, not causal explanations or root-cause evidence.')
st.dataframe(pd.DataFrame({'Time step': range(len(e)), 'Event token': e}), hide_index=True)
st.download_button('Download prediction JSON', __import__('json').dumps(result, indent=2),
                   file_name='tempra-prediction.json', mime='application/json')
