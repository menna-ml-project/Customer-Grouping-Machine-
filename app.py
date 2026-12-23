import streamlit as st
import pandas as pd, numpy as np, joblib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'outputs'; MOD=ROOT/'models'
st.set_page_config(page_title='Customer Segmentation',layout='wide')
st.title('Online Retail II — Customer Segmentation')
st.caption('RFM-based customer clustering using the selected tuned model.')
model=joblib.load(MOD/'final_customer_clustering_model.joblib'); scaler=joblib.load(MOD/'standard_scaler.joblib')
summary=json.load(open(OUT/'project_results_summary.json', encoding='utf-8'))
a,b,c=st.columns(3); a.metric('Customers',int(summary['customers'])); b.metric('Clean transactions',f"{int(summary['clean_rows']):,}"); c.metric('Selected model',str(summary['final_deployable_model']))
st.subheader('Assign a customer segment')
col1,col2,col3=st.columns(3)
with col1: rec=st.number_input('Recency (days)',min_value=0,value=30)
with col2: freq=st.number_input('Frequency (orders)',min_value=1,value=3)
with col3: mon=st.number_input('Monetary (£)',min_value=0.01,value=250.0)
if st.button('Predict customer cluster'):
 x=pd.DataFrame([[rec,np.log1p(freq),np.log1p(mon)]],columns=['Recency','Frequency','Monetary'])
 z=scaler.transform(x); label=int(model.predict(z)[0]); st.success(f'Customer assigned to Cluster {label}')
st.subheader('Model comparison')
metrics=pd.read_csv(OUT/'tuned_model_comparison.csv',index_col=0); st.dataframe(metrics.round(4),use_container_width=True)
st.subheader('Cluster profile')
st.dataframe(pd.read_csv(OUT/'final_cluster_profile.csv'),use_container_width=True)
st.subheader('Visual results')
for p in ['silhouette.png','davies_bouldin.png','calinski_harabasz.png']:
 if (OUT/p).exists(): st.image(str(OUT/p),caption=p.replace('_',' ').replace('.png','').title())
