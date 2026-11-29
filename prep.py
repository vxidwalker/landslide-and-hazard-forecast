import pandas as pd, numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
REG={
'North America':['United States','Canada','Bermuda'],
'Latin America & Caribbean':['Argentina','Barbados','Belize','Bolivia','Brazil','Chile','Colombia','Costa Rica','Cuba','Dominica','Dominican Republic','Ecuador','El Salvador','Grenada','Guatemala','Haiti','Honduras','Jamaica','Mexico','Nicaragua','Panama','Paraguay','Peru','Puerto Rico','Saint Kitts and Nevis','Saint Lucia','Saint Vincent and the Grenadines','Trinidad and Tobago','U.S. Virgin Islands','Venezuela'],
'Europe':['Albania','Austria','Bosnia and Herzegovina','Bulgaria','Croatia','Czechia','France','Germany','Greece','Iceland','Ireland','Isle of Man','Italy','Jersey','Luxembourg','Macedonia','Montenegro','Norway','Poland','Portugal','Romania','Russia','Serbia','Slovakia','Slovenia','Spain','Switzerland','Ukraine','United Kingdom'],
'Middle East & Central Asia':['Armenia','Azerbaijan','Georgia','Iran','Israel','Jordan','Kazakhstan','Kyrgyzstan','Lebanon','Oman','Saudi Arabia','Tajikistan','Turkey','United Arab Emirates','Uzbekistan','Yemen'],
'South Asia':['Afghanistan','Bangladesh','Bhutan','India','Nepal','Pakistan','Sri Lanka'],
'East & Southeast Asia':['Brunei','Cambodia','China','East Timor','Hong Kong','Indonesia','Japan','Laos','Malaysia','Mongolia','Myanmar [Burma]','North Korea','Philippines','Singapore','South Korea','Taiwan','Thailand','Vietnam'],
'Oceania':['American Samoa','Australia','Fiji','Guam','New Zealand','Papua New Guinea','Solomon Islands','Vanuatu'],
'Africa':['Algeria','Angola','Burkina Faso','Burundi','Cameroon','Democratic Republic of the Congo','Egypt','Ethiopia','Gabon','Ghana','Guinea','Ivory Coast','Kenya','Liberia','Madagascar','Malawi','Mauritius','Morocco','Namibia','Nigeria','Republic of the Congo','Rwanda','Sierra Leone','South Africa','Sudan','Swaziland','Tanzania','Uganda','Zambia']}
C2R={c:r for r,cs in REG.items() for c in cs}
def load():
    df=pd.read_csv('/mnt/user-data/uploads/Global_Landslide_Catalog_Cleaned_1.csv',parse_dates=['event_date'])
    df=df[df.event_import_source!='test'].copy()
    df['yr']=df.event_date.dt.year; df['month']=df.event_date.dt.month
    df['region_obs']=df.country_name.map(C2R)
    assert df.country_name.dropna().map(C2R).notna().all()
    # kNN fill of region for rows with no country (haversine on lat/lon)
    known=df.region_obs.notna()
    X=np.radians(df[['latitude','longitude']].values)
    knn=KNeighborsClassifier(n_neighbors=5,metric='haversine',weights='distance')
    from sklearn.model_selection import KFold
    accs=[]
    Xk=X[known.values]; yk=df.region_obs[known].values
    for tr,te in KFold(5,shuffle=True,random_state=1).split(Xk):
        knn.fit(Xk[tr],yk[tr]); accs.append((knn.predict(Xk[te])==yk[te]).mean())
    knn.fit(Xk,yk)
    df['region']=df.region_obs
    df.loc[~known,'region']=knn.predict(X[~known.values])
    df['region_imputed']=~known
    df.attrs['knn_cv_acc']=float(np.mean(accs))
    df['oregon']=(df.source_name=='Oregon DOT').astype(int)
    return df
if __name__=='__main__':
    df=load(); print(len(df), df.attrs['knn_cv_acc'], df.region_imputed.sum())
    print(df.region.value_counts()); print(df[df.yr>=2010].region.value_counts())
    w=df[(df.yr>=2010)]
    print(pd.crosstab(w.yr,w.region))
    print(df.groupby('yr').oregon.agg(['sum','mean']).round(3).loc[2006:])
    print(df[df.oregon==1].fatality_count.describe(), df[df.oregon==1].landslide_setting.value_counts().head(3))
    df.to_pickle('base.pkl')
