import datetime
import json
import streamlit as  st
import os.path
from 汽车项目 import DATA_DIR, nickname, budget, nature
if 'msg_list' not in st.session_state:
    st.session_state.msg_list=[]
if 'current_session_file' not in st.session_state:
    st.session_state.current_session_file=None
def ensure_data_dir():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

def save_session(nickname,nature,budget,messages,filename=None):
    ensure_data_dir()
    if filename is None:
        filename=datetime.datetime.now().strftime("%Y%m%d %H%M%S")+'.json'
    data={
        "nickname": nickname,
        "nature": nature,
        "budget": budget,
        "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "messages": messages
    }
    with open(os.path.join(DATA_DIR,filename),'w',encoding='utf-8')as f:
        json.dump(data,f,ensure_ascii=False,indent=4)
        return filename

def list_sessions():
    if not os.path.exists(DATA_DIR):
        return []
    return [f for f in os.listdir(DATA_DIR) if f.endswith('.json')]

def load_session(filename):
    with open(os.path.join(DATA_DIR,filename),'r',encoding='utf-8')as f:
        return json.load(f)

if st.button(f"📄 新建对话",width='stretch'):
    st.session_state.msg_list=[]
    st.session_state.current_session_file=None
    st.rerun()
st.caption('历史对话')

for fname in list_sessions():
    col1,col2=st.columns([4,1])
    with col1:
        if st.button(f'{fname[:-5][:14]}',key=f'load_{fname}',width='stretch'):
            data=load_session(fname)
            st.session_state.msg_list=data['messages']
            st.session_state.current_session_file=fname
            st.session_state.nickname=data.get('nickname',nickname)
            st.session_state.nature=data.get('nature',nature)
            st.session_state.budget=data.get('budget',budget)
            st.rerun()
    with col2:
        if st.button('🗑',key=f"del_{fname}"):
            os.remove(os.path.join(DATA_DIR,fname))
            if st.session_state.current_session_file==fname:
                st.session_state.msg_list=[]
                st.session_state.current_session_file=None
            st.rerun()
