"""Experimental signal-shift guard fitted only to unlabeled calibration EEG.

Detect gross amplitude / spectral distribution change, not emotion or intent.
"""
from dataclasses import dataclass
import numpy as np
from .command_data import CHANNELS,WINDOW,RATE,quality

UPPER_QUANTILE=.995

def shift_features(windows):
    """Window-local amplitude and spectral-ratio diagnostics, in microvolts."""
    x=np.asarray(windows,dtype=np.float64)
    if x.ndim!=3 or x.shape[1:]!=(len(CHANNELS),WINDOW) or not len(x) or not quality(x).all():
        raise ValueError("Expected quality-valid 17-channel windows.")
    x=x-x.mean(-1,keepdims=True)
    freq=np.fft.rfftfreq(WINDOW,1/RATE)
    spec=np.abs(np.fft.rfft(x*np.hanning(WINDOW),axis=-1))**2
    # Summed across all channels. High-frequency noise is deliberately evaluated
    # before the classifier's 4–30 Hz feature filtering.
    power=spec.sum(1)
    def band(lo,hi):return power[:,(freq>=lo)&(freq<hi)].sum(1)
    mid=np.maximum(band(4,30),1e-12)
    return np.column_stack((np.log1p(np.ptp(x,axis=-1).max(1)),
                            np.log1p(np.sqrt(np.mean(x*x,axis=(1,2)))),
                            np.log1p(band(35,100)/mid),
                            np.log1p(band(.5,4)/mid)))


@dataclass(frozen=True)
class SignalShiftGuard:
    upper: np.ndarray

    @classmethod
    def fit(cls,reference):
        z=shift_features(reference)
        if len(z)<30:raise ValueError("Need at least 30 reference windows.")
        median=np.median(z,axis=0)
        mad=1.4826*np.median(np.abs(z-median),axis=0)
        upper=np.maximum(np.quantile(z,UPPER_QUANTILE,axis=0),median+5*mad)
        return cls(upper)

    def accept_features(self,z):
        z=np.asarray(z)
        if z.ndim!=2 or z.shape[1]!=4 or not np.isfinite(z).all():raise ValueError("Invalid diagnostics.")
        return (z<=self.upper).all(1)

    def accept(self,windows):
        return self.accept_features(shift_features(windows))
