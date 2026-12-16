# Downloading from OpenStreetMap

cityImage downloads OpenStreetMap data through OSMnx. OSMnx sends Overpass API queries to the
public server `overpass-api.de`, unless told otherwise, and geocodes place names and addresses
with Nominatim. Both public services are run by volunteers, on donated servers, for the
OpenStreetMap community. This page sets out what a run asks of them and how to keep it light.

## What a run downloads

`image_of_the_city` sends these Overpass queries, each only when an element needs it:

| Data | Function | Queries | Needed for |
|---|---|---|---|
| Street network, `walk` (the default) | `network_from_osm` | 2 (one per walk filter) | every element |
| Street network, another type | `network_from_osm` | 1 | every element |
| Barriers: roads, water, coastline, railways, parks | `barriers_from_osm` | 1 | edges; districts with `district_barriers=True` or `open_space_districts=True` (then over the district area) |
| Buildings | `buildings_from_osm` | 1 | landmarks |
| Drive network of the district area | `network_from_osm` | 1 | districts (`district_network="drive"`, the default) |

A full run sends five queries. OSMnx splits an area larger than
`ox.settings.max_query_area_size` (50 × 50 km) into several queries. A place name or an address
adds a Nominatim request; coordinates (`distance_from_point`) and polygons (`polygon`) need none.

## Caching

OSMnx saves every answer in `ox.settings.cache_folder` (`./cache`, with
`ox.settings.use_cache = True`, the default). The same call again sends no query. Keep the
cache between runs, and point several scripts at the same folder rather than downloading the same
area twice. Delete it only to get newer data.

## Using the public servers well

- Keep `ox.settings.overpass_rate_limit = True` (the default): OSMnx asks the server for a free
  slot and waits for it before each query.
- Run one download at a time. Scripts in parallel against the same server use up its slots and
  get refused.
- When the server answers that it is busy (429 or 504; from OSMnx 2.2 also 502 "at
  capacity"), OSMnx waits and tries again. If it is still busy, stop and come back later: do not
  wrap downloads in a loop that keeps retrying.
- Say who you are: `ox.settings.http_user_agent = "my-project/1.0 (https://example.org)"`.
- Repeated or large downloads (many cities, sensitivity analyses, a class running the same
  notebook) are not what the public server is for. Use your own instance or a commercial one
  (below).

The usage policy of `overpass-api.de` is on the
[OpenStreetMap wiki](https://wiki.openstreetmap.org/wiki/Overpass_API#Public_Overpass_API_instances).
A client that ignores it is banned by IP address, sometimes permanently, and the ban then hits
everyone working from that machine. Nominatim has its own
[usage policy](https://operations.osmfoundation.org/policies/nominatim/): OSMnx keeps to one
request a second and caches the answers.

## An Overpass instance of your own

For repeated work, run Overpass on an extract of the region you study (for example from
[Geofabrik](https://download.geofabrik.de/)), following the
[installation guide](https://wiki.openstreetmap.org/wiki/Overpass_API/Installation), and point
OSMnx at it:

```python
import osmnx as ox

ox.settings.overpass_url = "http://localhost:12346/api"
```

cityImage then downloads from it, with no other change. Its data are as recent as the extract.
Commercial Overpass services are listed on the same wiki page as the public instances.

## Without downloading

Every step also takes data you already have: GeoDataFrames of the street network, buildings and
barriers, from files or other sources. The *Local Files* notebooks in the
[User Guide](notebooks/userGuide.rst) start from GeoPackages.
