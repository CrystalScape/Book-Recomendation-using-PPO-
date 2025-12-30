import tensorflow as tf 
import re
import string
import torch

def ConvertText(Texts:str):
    texts = ['Aku ingin buku yang bisa ku baca saat santai' , 'Berikan saya rekomendasi buku yang dapat di baca saat saya sedang sedih',
         'saya ingin buku tentang negri dongeng' , 'rekomendasi buku fantasi' , 'rekomendasi buku yang dapat menginspirasi saya untuk belajar' , 
         'saya ingin buku yang bisa menghibur saya saat sedih' , 'aku lagi sedih nih kasih aku rekomendasi buku dong' , 'aku lago bad mood' ,
         'kasih buku keren dong' , 'berikan rekomendasi buku apa saja' , 'aku lagi gabut nih kasih rekomendasi dong' , 'kasih rekomendasi buku yang mengharukan',
         'halo aku mau buku yang bisa bikin mod aku naik' , 'lagi malas nih' , 'aku pingin buku untuk saya bisa menginspirasi saya buat belajar sains' , 
         'kasih aku buku bergambar dong' , 'aku pingin buku bacaan yang ada sejarah nya']
    
    Texts = re.sub(r'(@[A-Za-z0-9]+)|([^0-9A-Za-z \t])|(\w+:\/\/\S+)|^rt|http.+?,' , '' , Texts)
    Texts = Texts.lower()
    Texts = Texts.translate(str.maketrans('' , '' , string.punctuation))
    texts = tf.convert_to_tensor(texts)
    x_txt = tf.keras.layers.TextVectorization(max_tokens=1000 , output_sequence_length=100)
    x_txt.adapt(texts)
    x_text = x_txt(tf.convert_to_tensor([Texts]))
    return torch.tensor(x_text.numpy() , dtype=torch.long)