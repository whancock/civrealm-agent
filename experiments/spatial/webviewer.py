"""
Interactive live map viewer (Leaflet) — a pure event-bus subscriber.

Same role as MapViewer (renders the agent's internal map + computed regions),
but instead of a flickery auto-refresh PNG it serves an interactive Leaflet
page: pan/zoom, a layer-toggle control (city zones / footprint / cities /
units), and hover tooltips showing per-tile info.  The agent's spatial
knowledge is exported as GeoJSON each turn; the page polls it and swaps
layers in place (no full reload).

Leaflet uses L.CRS.Simple — a flat, non-geographic coordinate system — so
the game grid maps straight in with no projection (game y is flipped to
ysize-y so north is up).  geopandas is not used; GeoJSON is built directly
from the shapely Region geometries at this render edge.

Decoupling unchanged: this is a subscriber.  The agent core never imports
it; main.py wires it onto system.event_bus.  Browsers block fetch() from
file://, so a tiny background http.server serves the game dir.
"""
from __future__ import annotations

import functools
import http.server
import json
import logging
import os
import threading
from typing import Any

log = logging.getLogger(__name__)

# Fixed default port so the viewer URL is stable across runs.
DEFAULT_PORT = 8131

from shapely.geometry import mapping
from shapely.ops import transform

from agent.oracle import facts_from_obs
from regions import (world_from_facts, landmasses, water_bodies,
                     city_workable_zones, civ_footprint)
from regions import materialize

REDRAW_ON = {"TilesDiscovered", "CityCreated", "CityDestroyed",
             "CityOwnerChanged", "TurnStarted", "GameStarted"}


def _flip(geom, ysize):
    """Flip game-y to north-up for Leaflet CRS.Simple (lat increases upward)."""
    return transform(lambda x, y, z=None: (x, ysize - y), geom)


def _fc(features):
    return {"type": "FeatureCollection", "features": features}


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):       # silence per-request logging
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


class WebMapViewer:
    def __init__(self, out_dir: str, *, wrapx: bool = True, wrapy: bool = False,
                 port: int = DEFAULT_PORT) -> None:
        self.out_dir = out_dir
        self.wrapx = wrapx
        self.wrapy = wrapy
        self._obs: dict[str, Any] | None = None
        self._dirty = False
        self._turn = 0
        os.makedirs(out_dir, exist_ok=True)
        self._write_index()
        self._write_state(_empty_state())
        self.port = self._serve(port)

    # ---- bus subscriber ----
    def on_event(self, event) -> None:
        if type(event).__name__ in REDRAW_ON:
            self._dirty = True
        self._turn = getattr(event, "turn", self._turn)

    def set_obs(self, obs: dict[str, Any]) -> None:
        self._obs = obs

    def render_if_dirty(self) -> bool:
        if self._dirty and self._obs is not None:
            self.render()
            self._dirty = False
            return True
        return False

    # ---- rendering ----
    def render(self) -> None:
        terrain = self._obs.get("map", {}).get("terrain") if self._obs else None
        if terrain is None:
            return
        xsize, ysize = terrain.shape[:2]

        facts = facts_from_obs(self._obs, wrapx=self.wrapx, wrapy=self.wrapy,
                               include_adjacency=False)
        world = world_from_facts(facts, xsize, ysize, self.wrapx, self.wrapy)

        lands = landmasses(world)
        waters = water_bodies(world)
        zones = city_workable_zones(world)
        foot = civ_footprint(world) if world.cities else None

        land_of = {t: r.meta["id"] for r in lands for t in r.tiles}
        water_of = {t: r.meta["class"] for r in waters for t in r.tiles}
        zone_tiles = set().union(*[set(z.tiles) for z in zones]) if zones else set()
        foot_tiles = set(foot.tiles) if foot else set()

        # Per-tile polygons (flipped), with hover properties.
        tiles = []
        for (x, y), terr in world.terrain.items():
            y0, y1 = ysize - y - 1, ysize - y
            tiles.append({
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates":
                             [[[x, y0], [x + 1, y0], [x + 1, y1], [x, y1], [x, y0]]]},
                "properties": {
                    "x": x, "y": y, "terrain": terr,
                    "land": land_of.get((x, y), -1),
                    "water": water_of.get((x, y), ""),
                    "zone": (x, y) in zone_tiles,
                    "foot": (x, y) in foot_tiles,
                },
            })

        def pt(x, y):
            return {"type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [x + 0.5, ysize - y - 0.5]},
                    "properties": {}}

        zone_features = []
        if zones:
            for z in zones:
                zone_features.append({
                    "type": "Feature",
                    "geometry": mapping(_flip(materialize(z.tiles), ysize)),
                    "properties": {},
                })

        foot_geo = mapping(_flip(foot.geometry, ysize)) if foot else None

        state = {
            "meta": {"turn": self._turn, "xsize": xsize, "ysize": ysize,
                     "known": len(world.terrain), "total": xsize * ysize,
                     "n_land": len(lands)},
            "tiles": _fc(tiles),
            "zones": _fc(zone_features) if zone_features else None,
            "footprint": ({"type": "Feature", "geometry": foot_geo, "properties": {}}
                          if foot_geo else None),
            "cities": _fc([pt(x, y) for (x, y) in world.cities]),
            "units": _fc([pt(x, y) for (x, y) in world.units]),
        }
        self._write_state(state)

    # ---- io / server ----
    def _write_state(self, state) -> None:
        with open(os.path.join(self.out_dir, "state.json"), "w", encoding="utf-8") as f:
            json.dump(state, f)

    def _write_index(self) -> None:
        with open(os.path.join(self.out_dir, "index.html"), "w", encoding="utf-8") as f:
            f.write(_INDEX_HTML)

    def _serve(self, port: int) -> int:
        """Serve the out dir on a FIXED port (stable URL across runs).

        ThreadingHTTPServer sets SO_REUSEADDR, so a port left in TIME_WAIT by
        a just-exited game rebinds immediately instead of drifting to the
        next number — the URL is the same every run.  We never scan to a
        different port; on the rare bind error we raise rather than silently
        move.  (On Windows SO_REUSEADDR also lets a second *live* server
        co-bind the same port, so if you ever see stale data, make sure the
        previous game process has actually exited.)
        """
        handler = functools.partial(_QuietHandler, directory=self.out_dir)
        try:
            httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
        except OSError as e:
            raise RuntimeError(
                f"web viewer port {port} is in use (another game still "
                f"running?) — free it or pass a different port"
            ) from e
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return port

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/index.html"


def _empty_state():
    return {"meta": {"turn": 0, "xsize": 0, "ysize": 0, "known": 0,
                     "total": 0, "n_land": 0},
            "tiles": _fc([]), "zones": None, "footprint": None,
            "cities": _fc([]), "units": _fc([])}


_INDEX_HTML = """<!doctype html><html><head><meta charset="utf-8">
<title>Agent map</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
html,body{margin:0;height:100%;background:#0f1115;color:#ddd;font-family:sans-serif}
#map{position:absolute;inset:0}
#info{position:absolute;z-index:1000;top:8px;left:50px;background:rgba(20,22,28,.85);
 padding:6px 12px;border-radius:6px;font-size:13px}
.leaflet-container{background:#0f1115}
.leaflet-tooltip{font-size:12px}
</style></head><body>
<div id="map"></div><div id="info">waiting for game…</div>
<script>
const LAND=["#6aa84f","#a0764e","#8a8a8a","#2f6b3a","#b5651d","#7a9e3f","#9c7c3c","#557a55"];
const map=L.map('map',{crs:L.CRS.Simple,minZoom:-6,zoomSnap:0.25,attributionControl:false});
const G={'Map':L.layerGroup(),'City zones':L.layerGroup(),'Civ footprint':L.layerGroup(),
 'Cities':L.layerGroup(),'Units':L.layerGroup()};
Object.values(G).forEach(g=>g.addTo(map));
L.control.layers(null,G,{collapsed:false}).addTo(map);
let started=false;
function kbounds(s){let a=1e9,b=1e9,c=-1e9,d=-1e9;
 s.tiles.features.forEach(f=>f.geometry.coordinates[0].forEach(p=>{
  a=Math.min(a,p[0]);c=Math.max(c,p[0]);b=Math.min(b,p[1]);d=Math.max(d,p[1]);}));
 return [[b,a],[d,c]];}
function fill(p){
 if(p.land>=0) return LAND[p.land%LAND.length];
 if(p.water==='Lake') return '#67d3e6';
 return '#2b6cb0';
}
function tip(p){
 let s=`(${p.x},${p.y}) · ${p.terrain}`;
 if(p.land>=0) s+=` · landmass #${p.land}`;
 else if(p.water) s+=` · ${p.water}`;
 if(p.zone) s+=' · zone';
 if(p.foot) s+=' · footprint';
 return s;
}
async function refresh(){
 let s; try{ s=await (await fetch('state.json?t='+Date.now())).json(); }catch(e){return;}
 const m=s.meta;
 document.getElementById('info').textContent=
  `turn ${m.turn} · ${m.known}/${m.total} tiles known · ${m.n_land} landmasses`;
 if(!started && m.xsize){
  started=true;
  [0,m.xsize].forEach(x=>L.polyline([[0,x],[m.ysize,x]],
   {color:'#e24b4a',weight:2,dashArray:'4',interactive:false}).addTo(map));
  const fit=L.control({position:'topleft'});
  fit.onAdd=function(){const b=L.DomUtil.create('button');b.textContent='fit';
   b.style.cssText='padding:4px 9px;cursor:pointer;font-size:13px';
   L.DomEvent.on(b,'click',e=>{L.DomEvent.stop(e);if(window._kb)map.fitBounds(window._kb,{padding:[20,20]});});
   return b;};
  fit.addTo(map);
 }
 if(m.xsize && s.tiles.features.length){
  window._kb=kbounds(s);
  if(!window._didFit){window._didFit=true;map.fitBounds(window._kb,{padding:[20,20]});}
 }
 G['Map'].clearLayers();
 L.geoJSON(s.tiles,{style:f=>({fillColor:fill(f.properties),fillOpacity:.9,
  color:'#0f1115',weight:.4}),onEachFeature:(f,l)=>l.bindTooltip(tip(f.properties),{sticky:true})}).addTo(G['Map']);
 G['City zones'].clearLayers();
 if(s.zones) L.geoJSON(s.zones,{style:{color:'#5dcaa5',weight:1.5,fill:true,fillOpacity:0.15,dashArray:'3'}}).addTo(G['City zones']);
 G['Civ footprint'].clearLayers();
 if(s.footprint) L.geoJSON(s.footprint,{style:{color:'#ff7f0e',weight:2.4,fill:false}}).addTo(G['Civ footprint']);
 G['Cities'].clearLayers();
 L.geoJSON(s.cities,{pointToLayer:(f,ll)=>L.circleMarker(ll,
  {radius:7,fillColor:'#fff',color:'#111',weight:1.5,fillOpacity:1})}).addTo(G['Cities']);
 G['Units'].clearLayers();
 L.geoJSON(s.units,{pointToLayer:(f,ll)=>L.circleMarker(ll,
  {radius:5,fillColor:'#111',color:'#fff',weight:1,fillOpacity:1})}).addTo(G['Units']);
}
setInterval(refresh,1500); refresh();
</script></body></html>
"""
