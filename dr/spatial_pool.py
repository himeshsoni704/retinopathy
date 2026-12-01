"""Streaming mean/max of blended native features, bounded to one tile-height strip."""
import numpy as np


class SpatialPool:
    def __init__(self, field, channels, patch, window):
        self.field = field
        self.patch = patch
        self.window = window
        self.top = 0
        self.values = np.zeros((channels,patch,field.shape[1]),np.float32)
        self.weights = np.zeros((patch,field.shape[1]),np.float32)
        self.total = np.zeros(channels,np.float64)
        self.maximum = np.full(channels,-np.inf,np.float32)
        self.support = 0

    def _flush(self, end):
        count = min(end-self.top, self.patch)
        if count <= 0:
            return
        field = self.field[self.top:self.top+count]
        weight = self.weights[:count]
        if np.any(field & (weight <= 0)):
            raise ValueError("Native feature tiling left uncovered retinal pixels")
        values = self.values[:,:count] / np.maximum(weight,1e-12)[None]
        selected = values[:,field]
        if selected.size:
            self.total += selected.sum(1,dtype=np.float64)
            self.maximum = np.maximum(self.maximum,selected.max(1))
            self.support += int(field.sum())
        self.values = np.roll(self.values,-count,axis=1)
        self.weights = np.roll(self.weights,-count,axis=0)
        self.values[:,-count:] = 0
        self.weights[-count:] = 0
        self.top += count
        # Gaps can only be entirely outside the field.
        if end > self.top:
            if self.field[self.top:end].any():
                raise ValueError("Skipped retinal rows")
            self.top = end

    def add(self, y, x, features):
        if y < self.top:
            raise ValueError("Feature tiles must be processed in row-major order")
        if y != self.top:
            self._flush(y)
        if features.shape != (len(self.total),self.patch,self.patch):
            raise ValueError("Expected native patch-sized features")
        self.values[:,:,x:x+self.patch] += features*self.window[None]
        self.weights[:,x:x+self.patch] += self.window

    def finish(self):
        self._flush(self.field.shape[0])
        if not self.support:
            raise ValueError("Empty retinal support")
        return np.r_[self.total/self.support,self.maximum].astype(np.float32)
