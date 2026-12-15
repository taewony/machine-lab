#!/usr/bin/env python
# coding: utf-8

# 코드 12-16

# In[ ]:


import folium

m = folium.Map(location=[37.566679, 126.978291])
m.save('seoul.html')
m

# 코드 12-17

# In[ ]:


# import folium

m = folium.Map(location=[37.566679, 126.978291], zoom_start=13)
m

# 코드 12-18

# In[ ]:


# import folium

m = folium.Map(location=[37.566679, 126.978291],
               zoom_start=13,
               width=640,
               height=480,
               tiles='cartodb positron'
              )
m

# 코드 12-19

# In[ ]:


# import folium

m = folium.Map(location=[37.566679, 126.978291],
               zoom_start=13,
               width=640,
               height=480
              )

folium.Marker(location=[37.579754,126.976681]).add_to(m)
m

# 코드 12-20

# In[ ]:


# import folium

m = folium.Map(location=[37.566679, 126.978291],
               zoom_start=13,
               width=640,
               height=480
              )

folium.Marker(location=[37.579754, 126.976681],
              tooltip='경복궁',
              popup='연락처:02-3700-3900'
             ).add_to(m)

m

# 코드 12-21

# In[ ]:


# import folium

m = folium.Map(location=[37.566679, 126.978291],
               zoom_start=13,
               width=640,
               height=480,
               tiles='cartodb positron'
              )

folium.Marker(location=[37.579754, 126.976681],
              icon=folium.Icon(color='red', icon='home')
             ).add_to(m)

m

# 코드 12-22

# In[ ]:


import pandas as pd
# import folium

df = pd.DataFrame({'이름':['경복궁', '덕수궁', '창경궁', '창덕궁'],
                   '위도':[37.579754, 37.566167, 37.580246, 37.582387],
                   '경도':[126.976681, 126.97517, 126.994833, 126.991701]})
display(df)

m = folium.Map(location=[37.566679, 126.978291],
               zoom_start=13,
               width=640,
               height=480,
               tiles='cartodb positron'
              )

for _, row in df.iterrows():
  folium.Marker([row['위도'], row['경도']], tooltip=row['이름']).add_to(m)
m

# 코드 12-23

# In[ ]:


from geopy.geocoders import Nominatim
geolocator = Nominatim(user_agent='Jeju v1.0')

loc = geolocator.geocode('경복궁')
print(loc.latitude)
print(loc.longitude)
print(loc.address)

# 코드 12-24

# In[ ]:


# from geopy.geocoders import Nominatim
# import folium

geolocator = Nominatim(user_agent='Jeju v1.0')
center = geolocator.geocode('서울특별시')
name = '경복궁'
loc = geolocator.geocode(name)

m = folium.Map(location=[center.latitude, center.longitude],
               zoom_start=12,
               tiles='cartodb positron',
               width=640,
               height=480
)

folium.Marker([loc.latitude, loc.longitude], tooltip=name).add_to(m)

m

# 코드 12-25

# In[ ]:


# import pandas as pd
# import folium
# from geopy.geocoders import Nominatim

geolocator = Nominatim(user_agent='Jeju v1.0')
center = geolocator.geocode('서울특별시')

df = pd.DataFrame()
df['이름'] = ['경복궁', '덕수궁', '창경궁', '창덕궁']

lat = []
lng = []
for _, row in df.iterrows():
  loc = geolocator.geocode(row['이름'])
  lat.append(loc.latitude)
  lng.append(loc.longitude)

df['위도'] = lat
df['경도'] = lng

m = folium.Map(location=[center.latitude, center.longitude],
               zoom_start=12,
               tiles='cartodb positron',
               width=640,
               height=480
)

for _, row in df.iterrows():
  folium.Marker([row['위도'], row['경도']], tooltip=row['이름']).add_to(m)

m
