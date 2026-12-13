"""Persistent fine observations with cached spatial tiles, never a sliding map.

Tiles are only a query index. They neither quantise nor merge the stored sensor
points, and do not discard old walls when the formation leaves an area.
"""
from collections.abc import MutableMapping
import numpy as np


class SpatialObstacleMap(MutableMapping):
    TILE_M = 4.

    def __init__(self, values=()):
        self._cells = {}
        self._tiles = {}
        self._arrays = {}
        self._tile_keys = None
        self.update(values)

    def __getitem__(self, key):
        return self._cells[key]

    def __iter__(self):
        return iter(self._cells)

    def __len__(self):
        return len(self._cells)

    def values(self):
        return self._cells.values()

    def _tile(self, point):
        return tuple(np.floor(np.asarray(point)/self.TILE_M).astype(int))

    def __setitem__(self, key, point):
        point = tuple(float(v) for v in point)
        if len(point) != 3 or not np.isfinite(point).all():
            raise ValueError('Obstacle point must be a finite XYZ observation')
        if key in self._cells:
            self.__delitem__(key)
        tile = self._tile(point)
        if tile not in self._tiles:
            self._tiles[tile] = {}
            self._tile_keys = None
        self._cells[key] = point
        self._tiles[tile][key] = point
        self._arrays.pop(tile, None)

    def __delitem__(self, key):
        point = self._cells.pop(key)
        tile = self._tile(point)
        del self._tiles[tile][key]
        self._arrays.pop(tile, None)
        if not self._tiles[tile]:
            del self._tiles[tile]
            self._tile_keys = None

    def query(self, lower, upper):
        """Exact closed AABB query over measured points; cached per tile."""
        lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        if (lower.shape != (3,) or upper.shape != (3,)
                or not np.isfinite([lower, upper]).all() or (lower > upper).any()):
            raise ValueError('Invalid obstacle query bounds')
        if not self._tiles:
            return np.empty((0, 3))
        if self._tile_keys is None:
            self._tile_keys = np.asarray(list(self._tiles), dtype=int).reshape(-1, 3)
        low, high = np.floor(lower/self.TILE_M), np.floor(upper/self.TILE_M)
        keys = self._tile_keys[((self._tile_keys >= low) & (self._tile_keys <= high)).all(axis=1)]
        chunks = []
        for key in keys:
            tile = tuple(key)
            if tile not in self._arrays:
                self._arrays[tile] = np.asarray(list(self._tiles[tile].values()), dtype=float).reshape(-1, 3)
            points = self._arrays[tile]
            inside = points[((points >= lower) & (points <= upper)).all(axis=1)]
            if len(inside):
                chunks.append(inside)
        return np.concatenate(chunks) if chunks else np.empty((0, 3))
