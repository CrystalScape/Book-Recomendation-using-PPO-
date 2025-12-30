import streamlit as st 
import torch 
import numpy as np
from DataTopK import Take_data
from Models import Gaussian_Transformers_Encoders
from save_promth import ConvertText
from PPO import PPOs

st.set_page_config('Book Recomendation' , '🤖' , layout='wide')
st.title('Insert Your Promth')
promths = st.text_input('Promth')
takes = st.slider('Number of view' , 1 , 200)
butns1 = st.button('Generate!')
models = Gaussian_Transformers_Encoders(768 , 12 , 0.5 , 1100 , 400)
optims = torch.optim.Adam(models.parameters() , 0.01)
PPO_alg = PPOs(0.99 , 0.01 , 0.5 , 0.95 , 0.2)
if butns1 : 
    st.write(f'you : {promths}')
    to_em = ConvertText(promths)
    models.load_state_dict(torch.load('PPO.pt'))
    Act , crit = models(to_em) 
    act1 = np.abs(np.reshape(Act.detach().numpy()[0] , (2,200)))
    l , s = Take_data(takes , act1)
    st.header('Rekomendasi dengan Rating Terbaik')
    st.dataframe(l)
    st.header('Rekomendasi dengan Rating Buruk')
    st.dataframe(s)
    st.session_state.acts = Act
    st.session_state.c = crit
buts1 = st.button('I Dont Like it')
buts2 = st.button('Thanks')
if buts1 : 
    reward = -10
    PPO_alg.collect(st.session_state.acts[0].detach().numpy() , 
                    st.session_state.c[0][0].detach().numpy() , reward)
    PPO_alg.Trains(optims , models , reward)
if buts2 : 
    reward = 20
    PPO_alg.collect(st.session_state.acts[0].detach().numpy() , 
                    st.session_state.c[0][0].detach().numpy() , reward)
    PPO_alg.Trains(optims , models , reward)
    