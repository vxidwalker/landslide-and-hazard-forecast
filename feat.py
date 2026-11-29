import numpy as np, pandas as pd
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return c-h,c+h
SIZE=['small','medium','large','very_large+','unknown']
TRIG=['downpour','rain','continuous_rain','tropical_cyclone','monsoon','earthquake','snow_melt_freeze','anthropogenic','unknown','other']
SETT=['unknown','above_road','below_road','natural_slope','urban','mine','above_river','other']
CAT=['landslide','mudslide','rock_fall','debris_flow','complex','other']
ACC=['exact_1km','5_10km','25km_plus','unknown']
def add_features(d):
    d=d.copy()
    d['size_g']=d.landslide_size.replace({'very_large':'very_large+','catastrophic':'very_large+'}).where(d.landslide_size.isin(['small','medium','large','very_large','catastrophic','unknown']),'unknown')
    tm={'snowfall_snowmelt':'snow_melt_freeze','freeze_thaw':'snow_melt_freeze','mining':'anthropogenic','construction':'anthropogenic','leaking_pipe':'anthropogenic','dam_embankment_collapse':'anthropogenic','vibration':'anthropogenic','flooding':'other','no_apparent_trigger':'other','volcano':'other'}
    d['trig_g']=d.landslide_trigger.replace(tm).where(lambda s:s.isin(TRIG),'other')
    d['sett_g']=d.landslide_setting.where(d.landslide_setting.isin(SETT),'other')
    d['cat_g']=d.landslide_category.where(d.landslide_category.isin(CAT[:5]),'other')
    d['acc_g']=d.location_accuracy.replace({'exact':'exact_1km','1km':'exact_1km','5km':'5_10km','10km':'5_10km','25km':'25km_plus','50km':'25km_plus','100km':'25km_plus','250km':'25km_plus'}).where(lambda s:s.isin(ACC),'unknown')
    d['pop_missing']=d.admin_division_population.isna().astype(float)
    d['logpop']=np.log10(d.admin_division_population.fillna(0)+1)
    d['logpop']=np.where(d.pop_missing==1,0,d.logpop)
    d['sin1']=np.sin(2*np.pi*d.month/12); d['cos1']=np.cos(2*np.pi*d.month/12)
    d['year_c']=d.yr-2013.5
    return d
