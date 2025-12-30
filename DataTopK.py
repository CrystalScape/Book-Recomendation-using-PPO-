import pandas as pd

def Take_data(n_take:int , factors) : 
    df = pd.read_csv('goodreads_data.csv')
    df_large = df.drop(columns=['Unnamed: 0']).nlargest(200 , 'Avg_Rating')
    df_smaller = df.drop(columns=['Unnamed: 0']).nsmallest(200 , 'Avg_Rating')
    df_large['factor'] = factors[0]
    df_smaller['factor'] = factors[1]
    df_large = df_large.sort_values('factor' , ascending=False)
    df_smaller = df_smaller.sort_values('factor' , ascending=False)
    return df_large.head(n=n_take) , df_smaller.head(n=n_take)


    