from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, detrend

# Resolve paths from this file's location, so it works from any notebook folder
DATA = Path(__file__).resolve().parent.parent / "data"
FS = 20
N_SAMPLES = 12000
STAGES = ["low", "moderate", "advanced"]


def load_meta():
    meta = pd.read_excel(DATA / "Data description.xlsx", sheet_name="All", header=2)
    meta.columns = [c.strip() for c in meta.columns]
    meta["stage"] = pd.cut(meta["Dilatation (cm)"], [0, 4.5, 6.5, 10], labels=STAGES)
    return meta


def load_signal(pid, band=(0.1, 3)):
    x = np.loadtxt(DATA / "signals" / f"{pid}.txt")[:N_SAMPLES]
    x = detrend(x)
    sos = butter(4, band, btype="band", fs=FS, output="sos")
    return sosfiltfilt(sos, x)


def load_all():
    meta = load_meta()
    signals = {pid: load_signal(pid) for pid in meta["Participant"]}
    return meta, signals