"""Geohash decoding and distances (no external dependency)."""
from __future__ import annotations

import numpy as np

_BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"
_EARTH_KM = 6371.0


def decode_geohash(gh: str) -> tuple[float, float]:
    """Return (lat, lon) of the centre of the geohash cell."""
    lat, lon = [-90.0, 90.0], [-180.0, 180.0]
    even = True
    for ch in gh.strip().lower():
        n = _BASE32.index(ch)
        for bit in (16, 8, 4, 2, 1):
            rng = lon if even else lat
            mid = (rng[0] + rng[1]) / 2
            if n & bit:
                rng[0] = mid
            else:
                rng[1] = mid
            even = not even
    return (lat[0] + lat[1]) / 2, (lon[0] + lon[1]) / 2


def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorised great-circle distance in km."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * _EARTH_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def geohash_distance_km(gh_a: str, gh_b: str) -> float:
    a, b = decode_geohash(gh_a), decode_geohash(gh_b)
    return float(haversine_km(a[0], a[1], b[0], b[1]))
