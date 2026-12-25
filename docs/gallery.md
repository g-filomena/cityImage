# Gallery

The computational Image of the City of a few cities, each from one call to
`image_of_the_city` and drawn by `explore()` with the symbols of Lynch's legend. Paths of all
classes, nodes and landmarks of classes 1–2, edges and districts; the interactive maps hold every
class as a layer of its own. All data © OpenStreetMap contributors.

## Freiburg im Breisgau

2 km around the Münster. The railways, major roads and the Dreisam are the edges; the
strongest paths are the Stefan-Meier-Straße and the Kaiser-Joseph-Straße, the main street of the
old town, then the Breisacher Straße and the Eschholzstraße.

```python
img = ci.image_of_the_city(
    "Münsterplatz, Freiburg im Breisgau, Germany",
    download_method="distance_from_address",
    distance=2000,
    crs="EPSG:32632",
)
img.explore()
```

![Freiburg im Breisgau](_static/gallery/freiburg.png)

## Sarajevo

2.5 km around the centre, in the valley of the Miljacka. Čobanija, Alipašina and Kulovića are the
strongest paths, with Obala Kulina bana along the river.

```python
img = ci.image_of_the_city(
    (43.858, 18.418),
    download_method="distance_from_point",
    distance=2500,
    crs="EPSG:32634",
)
img.explore()
```

![Sarajevo](_static/gallery/sarajevo.png)

## Boston

1.5 km around Boston Common, the area of Lynch's own study (*The Image of the City*, 1960,
chapter 2). The John F. Fitzgerald Surface Road, along the Rose Kennedy Greenway, and Purchase
Street are the strongest paths, then Essex Street. The edges are the water, the railways and the
expressways: OpenStreetMap tags many of Boston's central streets as primary roads, which as
barriers would add some 40 km of edges to the 16 km along the water, where Lynch's interviewees saw
above all the Charles River, so `include_primary_barriers=False` leaves them out and keeps the
motorways and trunk roads.
As in Filomena, Verstegen & Manley (2019), the districts partition the drive network within
8 km of City Hall, here at a finer resolution. Of the 13 districts Lynch's interviewees named,
the 12 within the study area fall in 7 different ones: Beacon Hill, the West End and Scollay
Square share one, as do the Financial District, the Shopping District and the Waterfront, and
the Common and Chinatown.

```python
# the drive network within 8 km of City Hall, which the districts partition
drive_nodes, drive_edges = ci.network_from_osm(
    (42.3603, -71.0580),
    download_method="distance_from_point",
    distance=8000,
    network_type="drive",
    crs="EPSG:32619",
)
img = ci.image_of_the_city(
    (42.357, -71.064),
    download_method="distance_from_point",
    distance=1500,
    crs="EPSG:32619",
    district_nodes=drive_nodes,
    district_edges=drive_edges,
    config=ci.CityImageConfig(district_resolution=3, include_primary_barriers=False),
)
img.explore()
```

![Boston](_static/gallery/boston.png)
