

#!/usr/bin/env python
# SARID inference: estimate rain intensity (mm/h) and density class from an audio OR video file.
#   python sarid_infer.py clip.mp3 clip.mp4 --bundle work/sarid_bundle.pt --plot out.png
# The bundle (written by the notebook) holds the best model found (Transformer, classical ML, or a blend) and the noise gate.
# NOTE: the bundle is a pickle - only load bundles you created yourself.
import os, re, sys, io, csv, argparse, shutil, subprocess
import numpy as np

SR = 22050; SEG_SEC = 4; SEG = SR * SEG_SEC; T_FRAMES = 1 + SEG // 512
AUDIO_EXT = (".mp3", ".wav", ".flac", ".ogg", ".m4a")
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".webm")
EDGES = [0.4, 1.24, 2.49]                      # mm/h class edges used by the SARID repo
NAMES = ["light", "moderate", "heavy", "violent (rainstorm)"]

def density_class(x):
    return NAMES[int(np.digitize(x, EDGES, right=True))]

def _find_ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")
FFMPEG = _find_ffmpeg()

def _model_class():
    import torch.nn as nn
    class RainTransformer(nn.Module):
        def __init__(self, d_model=128, nhead=4, ff=512, layers=4):
            super().__init__()
            self.encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=ff, batch_first=True)
            self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=layers)
            self.layer1 = nn.Sequential(self.transformer_encoder)
            self.layer4 = nn.Sequential(nn.AdaptiveAvgPool2d(16))
            self.fc1 = nn.Linear(256, 128); self.fc3 = nn.Linear(128, 1)
        def forward(self, x):
            h = self.layer1(x).transpose(2, 1)
            return self.fc3(self.fc1(self.layer4(h.unsqueeze(1)).flatten(1)))
    return RainTransformer

def load_bundle(path):
    import torch
    b = torch.load(path, map_location="cpu", weights_only=False); model = None
    if b.get("state_dict") is not None:
        model = _model_class()(); model.load_state_dict(b["state_dict"]); model.eval()
    return dict(model=model, feat=b.get("feat"), ml=b.get("ml"), gate=b.get("gate"), kind=b.get("kind", "dl"), info=b.get("info", {}))

def load_audio(path):
    import librosa
    if path.lower().endswith((".mp3", ".wav", ".flac", ".ogg")):
        try: return librosa.load(path, sr=SR, mono=True)[0]
        except Exception: pass
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-vn", "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"], capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()

def feature(name, seg):
    import librosa
    y = librosa.util.normalize(seg)
    if name == "mfcc128":
        m = librosa.util.normalize(librosa.feature.mfcc(y=y, sr=SR, n_mfcc=128))
    else:
        mel = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=128)
        m = librosa.util.normalize(librosa.amplitude_to_db(np.abs(mel)))
    if m.shape[1] < T_FRAMES: m = np.pad(m, ((0, 0), (0, T_FRAMES - m.shape[1])))
    return m[:, :T_FRAMES].astype(np.float32)

def pool(F):                                    # (N, F, T) -> (N, 2F): mean and std over time (noise-gate input)
    return np.concatenate([F.mean(2), F.std(2)], axis=1)

# --- HAND-CRAFTED FEATURES (begin) ---
def _kurt(x):
    x = np.asarray(x, dtype=np.float64); v = x.var()
    return float(((x - x.mean()) ** 4).mean() / (v * v + 1e-12) - 3.0)

def _hand(seg):
    # ~370 interpretable features of one 4 s segment; absolute loudness is kept on purpose (rain gets louder)
    import librosa
    y = np.asarray(seg, dtype=np.float32); out, nm = [], []
    def add(n, v): out.append(float(v)); nm.append(n)
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=512)) ** 2 + 1e-12          # power (513, T)
    mag = np.sqrt(S); freqs = librosa.fft_frequencies(sr=SR, n_fft=1024)
    lm = librosa.power_to_db(librosa.feature.melspectrogram(S=S, sr=SR, n_mels=64))   # (64, T)
    for i in range(64):
        r = lm[i]; add(f"mel{i}_mean", r.mean()); add(f"mel{i}_std", r.std()); add(f"mel{i}_p10", np.percentile(r, 10)); add(f"mel{i}_p90", np.percentile(r, 90))
    mf = librosa.feature.mfcc(S=lm, n_mfcc=20); dm = librosa.feature.delta(mf, width=5)
    for i in range(20): add(f"mfcc{i}_mean", mf[i].mean()); add(f"mfcc{i}_std", mf[i].std()); add(f"dmfcc{i}_std", dm[i].std())
    flux = np.sqrt((np.clip(np.diff(mag, axis=1), 0, None) ** 2).sum(0))
    series = dict(centroid=librosa.feature.spectral_centroid(S=mag, sr=SR)[0], bandwidth=librosa.feature.spectral_bandwidth(S=mag, sr=SR)[0],
                  rolloff=librosa.feature.spectral_rolloff(S=mag, sr=SR)[0], flatness=librosa.feature.spectral_flatness(S=mag)[0],
                  zcr=librosa.feature.zero_crossing_rate(y, frame_length=1024, hop_length=512)[0], rms=librosa.feature.rms(S=mag, frame_length=1024)[0],
                  onset=librosa.onset.onset_strength(S=lm, sr=SR)[0], flux=flux)
    for k, v in series.items(): add(f"{k}_mean", v.mean()); add(f"{k}_std", v.std()); add(f"{k}_p95", np.percentile(v, 95))
    con = librosa.feature.spectral_contrast(S=mag, sr=SR)
    for i in range(con.shape[0]): add(f"contrast{i}_mean", con[i].mean()); add(f"contrast{i}_std", con[i].std())
    tot = S.sum(0) + 1e-12
    for lo, hi in ((0, 500), (500, 2000), (2000, 6000), (6000, 1e9)):
        sh = S[(freqs >= lo) & (freqs < hi)].sum(0) / tot; add(f"band{int(lo)}_share_mean", sh.mean()); add(f"band{int(lo)}_share_std", sh.std())
    lev = 10 * np.log10(tot); on = series["onset"]
    add("level_db_mean", lev.mean()); add("level_db_p95", np.percentile(lev, 95)); add("level_db_std", lev.std())
    add("impulse_density", (on > on.mean() + 2 * on.std()).mean()); add("kurtosis_wave", _kurt(y)); add("kurtosis_frame_energy", _kurt(tot))
    return np.nan_to_num(np.array(out, dtype=np.float32)), nm

def feat_hand(seg): return _hand(seg)[0]
def hand_feature_names(): return _hand(np.random.default_rng(0).normal(0, 0.1, SEG).astype(np.float32))[1]
# --- HAND-CRAFTED FEATURES (end) ---

class MeanEnsemble:                              # average of several fitted regressors (picklable via this module)
    def __init__(self, models): self.models = list(models)
    def predict(self, X): return np.mean([m.predict(X) for m in self.models], axis=0)

def parse_label(path):
    m = re.match(r"^\d{4}-\d{2}-\d{2} \d{2}-\d{2}-\d{2}_(\d+(?:\.\d+)?)_", os.path.basename(path))
    return float(m.group(1)) if m else None

def clip_stem(path):
    s = re.sub(r"\.(mp3|mp4|wav|flac|ogg|mov|avi|mkv|webm|m4a).*$", "", os.path.basename(path))
    return re.sub(r"(_cut\[[^\]]*\])?(_segment\[[^\]]*\])?$", "", s)

def load_bg_csv(path):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, skipinitialspace=True):
            r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
            try: s, e = float(r["n_start"]), float(r["n_end"])
            except Exception: continue
            if 0 <= s < e <= 66: out.setdefault(r["filename"], []).append((s, min(e, 60.0), [t.strip() for t in r["n_type"].split(",")]))
    return out

def analyze(path, bundle, hop_sec=4.0, bg=None):
    import torch
    kind = "video" if os.path.splitext(path)[1].lower() in VIDEO_EXT else "audio"
    y = load_audio(path)
    if len(y) < SR: raise ValueError("less than 1 second of audio in " + path)
    hop = max(1, int(hop_sec * SR)); starts = list(range(0, max(1, len(y) - SEG + 1), hop))
    if len(y) - (starts[-1] + SEG) > SR: starts.append(len(y) - SEG)          # cover the tail
    wins = [np.pad(y[s:s + SEG], (0, max(0, SEG - len(y[s:s + SEG])))) for s in starts]
    need_h = bundle.get("ml") is not None or bundle.get("gate") is not None
    H = np.stack([feat_hand(w) for w in wins]) if need_h else None
    preds = []
    if bundle.get("model") is not None:
        F = np.stack([feature(bundle["feat"], w) for w in wins]); X = torch.from_numpy(F).transpose(1, 2); out = []
        with torch.no_grad():
            for i in range(0, len(X), 64): out.append(bundle["model"](X[i:i + 64]).squeeze(1))
        preds.append(torch.cat(out).numpy())
    if bundle.get("ml") is not None: preds.append(np.asarray(bundle["ml"].predict(H), dtype=float))
    p = np.clip(np.mean(preds, axis=0), 0, None)
    gate = bundle.get("gate")
    pn = gate.predict_proba(H)[:, 1] if gate is not None else np.zeros(len(p))
    w = 1.0 - pn
    if w.sum() < 1e-3: w = np.ones_like(w)
    est = float((w * p).sum() / w.sum()); sd = float(np.sqrt((w * (p - est) ** 2).sum() / w.sum()))
    neff = float(w.sum() ** 2 / (w ** 2).sum()); ci = 1.96 * sd / np.sqrt(max(neff, 1.0))
    return dict(path=path, kind=kind, duration=len(y) / SR, y=y, starts=[s / SR for s in starts], seg_pred=p, noise_prob=pn,
                intensity=est, intensity_plain=float(p.mean()), ci95=float(ci), density=density_class(est),
                n_noisy=int((pn > 0.5).sum()), label=parse_label(path), bg=bg, gate_used=gate is not None, model_kind=bundle.get("kind", "dl"), model_name=bundle.get("info", {}).get("best"))

def print_summary(r):
    print("=" * 78); print(f"{r['kind'].upper()}: {os.path.basename(r['path'])}")
    print(f"  model: {r.get('model_name') or r.get('model_kind')}")
    print(f"  duration {r['duration']:.1f}s | {len(r['seg_pred'])} analysed windows | noisy windows (gate): {r['n_noisy']}" + ("" if r["gate_used"] else " (no gate in bundle)"))
    print(f"  rain intensity: {r['intensity']:.2f} mm/h  (+/- {r['ci95']:.2f}, 95% across windows)   [plain mean {r['intensity_plain']:.2f}]")
    print(f"  density class : {r['density']}")
    if r["label"] is not None:
        print(f"  label in file name: {r['label']:.2f} mm/h ({density_class(r['label'])}) -> abs.error {abs(r['intensity'] - r['label']):.2f} mm/h, class {'MATCH' if density_class(r['label']) == r['density'] else 'differs'}")

def plot_analysis(r, out=None, show=True):
    import matplotlib
    if not show: matplotlib.use("Agg")
    import matplotlib.pyplot as plt, librosa
    vid = r["kind"] == "video"
    fig = plt.figure(figsize=(13, 9 if vid else 6.4))
    gs = fig.add_gridspec(3 if vid else 2, 5, height_ratios=([1.1, 1.4, 1.6] if vid else [1.4, 1.6]))
    row = 0
    if vid:
        for k, t in enumerate(np.linspace(1, max(2, r["duration"] - 1), 5)):
            raw = subprocess.run([FFMPEG, "-v", "error", "-ss", f"{t:.2f}", "-i", r["path"], "-frames:v", "1", "-vf", "scale=360:-2", "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True).stdout
            ax = fig.add_subplot(gs[0, k]); ax.axis("off"); ax.set_title(f"{t:.0f}s", fontsize=8)
            if raw:
                from PIL import Image
                ax.imshow(Image.open(io.BytesIO(raw)).convert("RGB"))
        row = 1
    ax = fig.add_subplot(gs[row, :]); S = librosa.power_to_db(librosa.feature.melspectrogram(y=r["y"], sr=SR, n_mels=128), ref=np.max)
    ax.imshow(S, origin="lower", aspect="auto", cmap="magma", extent=[0, r["duration"], 0, 128]); ax.set_ylabel("mel bin"); ax.set_title("log-mel spectrogram" + ("  (white boxes = annotated background noise)" if r["bg"] else ""))
    for s, e, ty in (r["bg"] or []): ax.axvspan(s, e, ymin=0, ymax=1, facecolor="none", edgecolor="white", lw=1.2, ls="--"); ax.text(s, 118, ",".join(ty), color="white", fontsize=7)
    ax2 = fig.add_subplot(gs[row + 1, :], sharex=ax)
    for s, p, pn in zip(r["starts"], r["seg_pred"], r["noise_prob"]):
        ax2.bar(s + SEG_SEC / 2, p, width=SEG_SEC * 0.9, color=("#d95f02" if pn > 0.5 else "#3b6ea5"), alpha=.8)
    ax2.axhline(r["intensity"], color="k", lw=1.6, label=f"estimate {r['intensity']:.2f} mm/h ({r['density']})")
    if r["label"] is not None: ax2.axhline(r["label"], color="g", ls="--", lw=1.4, label=f"label {r['label']:.2f} mm/h")
    for e in EDGES: ax2.axhline(e, color="grey", lw=.5, ls=":")
    ax2.set_xlabel("time (s)"); ax2.set_ylabel("mm/h"); ax2.legend(loc="upper right", fontsize=8); ax2.set_title("per-window prediction (orange = flagged as background noise, down-weighted)")
    ax.set_xlim(0, r["duration"]); plt.tight_layout()
    if out: plt.savefig(out, dpi=130)
    if show: plt.show()
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser(description="Estimate rain intensity / density from audio or video")
    ap.add_argument("files", nargs="+"); ap.add_argument("--bundle", default="work/sarid_bundle.pt")
    ap.add_argument("--hop", type=float, default=4.0, help="window hop in seconds (windows are 4 s)")
    ap.add_argument("--plot", default=None, help="save a figure (a suffix is added for several files)")
    ap.add_argument("--bg-csv", default=None, help="optional audio_background.csv to overlay annotated noise")
    a = ap.parse_args(); b = load_bundle(a.bundle); bgs = load_bg_csv(a.bg_csv) if a.bg_csv else {}
    for i, f in enumerate(a.files):
        r = analyze(f, b, a.hop, bgs.get(clip_stem(f))); print_summary(r)
        if a.plot:
            o = a.plot if len(a.files) == 1 else re.sub(r"(\.\w+)$", f"_{i}\\1", a.plot); plot_analysis(r, o, show=False); print("  figure ->", o)

if __name__ == "__main__":
    main()


