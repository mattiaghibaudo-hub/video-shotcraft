#!/usr/bin/env python3
"""Short verticali (1080x1920) da un brano: pezzo migliore della canzone + testo a schermo
parola per parola + sfondo di arte generativa che reagisce all'audio.

    python3 lyric_shorts.py audio/brano.mp3 --lyrics audio/testo.txt --count 3 --dur 25 \
        --title "CHISSÀ" --artist "GERA QUELLOVERO"

Passi:
  1. trascrizione con faster-whisper (timestamp per parola, salvati in cache .words.json);
     se c'è --lyrics il testo ufficiale viene allineato sui tempi di Whisper (molto più affidabile sul rap)
  2. scelta dei segmenti: energia + presenza della voce + righe che si ripetono (ritornello)
  3. per ogni segmento: sfondo generativo (stili "smoke" e "tiles", palette ambra/oliva come la copertina)
     che pulsa su volume, bassi e attacchi; testo karaoke in ASS dentro la zona sicura di TikTok/Reels
"""
import argparse
import json
import re
import subprocess
import tempfile
import wave
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

FPS = 30
W, H = 1080, 1920          # uscita
RW, RH = 540, 960          # risoluzione di render dello sfondo (poi lanczos x2 + grana in ffmpeg)
FONT_DIR = "/usr/share/fonts/opentype/inter"
FONT = "Inter Display"
SR = 22050

# palette presa dalla copertina: nero caldo, oliva, ambra delle piastrelle, crema
PALETTE = [(0.00, (10, 9, 7)), (0.30, (38, 37, 20)), (0.55, (104, 78, 34)),
           (0.78, (204, 146, 70)), (1.00, (246, 226, 182))]


# ----------------------------------------------------------------------------- audio
def ff_decode(path, sr, mono=True):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1" if mono else "2", "-ar", str(sr), "-f", "f32le", "-"]
    a = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)
    return a if mono else a.reshape(-1, 2)


def features(a, sr):
    """Per fotogramma (30 fps): volume, bassi, attacchi, fase (avanza più veloce quando il pezzo spinge)."""
    hop = sr // FPS
    n = len(a) // hop
    win = np.hanning(hop * 2)
    rms, bass, flux = np.zeros(n), np.zeros(n), np.zeros(n)
    prev = None
    freqs = np.fft.rfftfreq(hop * 2, 1 / sr)
    lo = freqs < 150
    for i in range(n):
        seg = a[i * hop: i * hop + hop * 2]
        if len(seg) < hop * 2:
            seg = np.pad(seg, (0, hop * 2 - len(seg)))
        sp = np.abs(np.fft.rfft(seg * win))
        rms[i] = np.sqrt(np.mean(seg ** 2))
        bass[i] = sp[lo].sum()
        if prev is not None:
            flux[i] = np.maximum(sp - prev, 0).sum()
        prev = sp

    def norm(x, sm):
        x = gaussian_filter1d(x, sm) if sm else x
        lo_, hi_ = np.percentile(x, 5), np.percentile(x, 98)
        return np.clip((x - lo_) / (hi_ - lo_ + 1e-9), 0, 1)

    rms_n = norm(rms, 2)
    bass_n = norm(bass, 1)
    on = norm(flux - gaussian_filter1d(flux, 8), 0)
    # attacchi: picchi che decadono (così il lampo dura qualche fotogramma)
    env = np.zeros(n)
    for i in range(n):
        env[i] = max(on[i] if on[i] > 0.45 else 0, (env[i - 1] * 0.82) if i else 0)
    phase = np.cumsum(0.35 + 0.9 * rms_n) / FPS
    return {"rms": rms_n, "bass": bass_n, "onset": env, "phase": phase}


# ----------------------------------------------------------------------------- testo
def transcribe(path, model_size, cache):
    if cache.exists():
        return [tuple(w) for w in json.loads(cache.read_text())]
    from faster_whisper import WhisperModel
    a = ff_decode(path, 16000)
    m = WhisperModel(model_size, device="cpu", compute_type="int8")
    segs, _ = m.transcribe(a, language="it", word_timestamps=True, beam_size=5, condition_on_previous_text=False)
    words = merge_elisions([(x.start, x.end, x.word.strip()) for s in segs for x in s.words if x.word.strip()])
    cache.write_text(json.dumps(words, ensure_ascii=False, indent=0))
    return words


def merge_elisions(words):
    out = []
    for s, e, w in words:
        if out and w[:1] in "'’":
            ps, _, pw = out[-1]
            out[-1] = (ps, e, pw + w)
        else:
            out.append((s, e, w))
    return out


def norm_tok(s):
    return re.sub(r"[^\w]", "", s.lower())


def nw_align(A, B, match=3, mis=-1, gap=-1):
    """Allineamento globale (Needleman-Wunsch): coppie (i, j) con A[i] == B[j].
    A differenza del "blocco più lungo", non aggancia un ritornello alla sua ripetizione sbagliata."""
    n, m = len(A), len(B)
    S = np.zeros((n + 1, m + 1), np.int32)
    S[:, 0] = np.arange(n + 1) * gap
    S[0, :] = np.arange(m + 1) * gap
    P = np.zeros((n + 1, m + 1), np.int8)   # 0 diag, 1 su, 2 sinistra
    Bv = np.array(B, dtype=object)
    for i in range(1, n + 1):
        sc = np.where(Bv == A[i - 1], match, mis)
        diag = S[i - 1, :-1] + sc
        up = S[i - 1, 1:] + gap
        best = np.maximum(diag, up)
        P[i, 1:] = np.where(diag >= up, 0, 1)
        row = S[i]
        for j in range(1, m + 1):   # il passo "sinistra" dipende dalla riga corrente
            v = best[j - 1]
            if row[j - 1] + gap > v:
                v, P[i, j] = row[j - 1] + gap, 2
            row[j] = v
    i, j, out = n, m, []
    while i > 0 and j > 0:
        if P[i, j] == 0:
            if A[i - 1] == B[j - 1]:
                out.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif P[i, j] == 1:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def align_lyrics(words, text):
    """Testo ufficiale sui tempi di Whisper. Ritorna (start, end, parola, fine_riga)."""
    # Whisper spesso spezza le parole tronche ("Chi" + "sa" per "chissà"): le riunisce se il testo le ha unite
    lyr = {norm_tok(t) for t in text.split()}
    merged = []
    for w in words:
        if merged and ((norm_tok(merged[-1][2]), norm_tok(w[2])) == ("chi", "sa")
                       or (norm_tok(merged[-1][2]) not in lyr and norm_tok(merged[-1][2] + w[2]) in lyr)):
            merged[-1] = (merged[-1][0], w[1], merged[-1][2] + w[2])
        else:
            merged.append(w)
    words = [(s, e, "chissà" if norm_tok(x) == "chisa" else x) for s, e, x in merged]
    toks = []
    for line in text.splitlines():
        parts = line.split()
        for j, p in enumerate(parts):
            toks.append([p, j == len(parts) - 1])
    if not toks:
        return []
    times = [None] * len(toks)
    for a, b in nw_align([norm_tok(w[2]) for w in words], [norm_tok(t[0]) for t in toks]):
        times[b] = (words[a][0], words[a][1])
    known = [i for i, t in enumerate(times) if t]
    if not known:
        raise SystemExit("Nessuna parola del testo coincide con la trascrizione: controlla il file --lyrics.")
    out = []
    for i, (tok, eol) in enumerate(toks):
        if times[i] is None:
            prev = max((k for k in known if k < i), default=None)
            nxt = min((k for k in known if k > i), default=None)
            if prev is None or nxt is None:
                continue  # fuori dalla parte cantata riconosciuta
            t0, t1 = times[prev][1], times[nxt][0]
            if t1 - t0 > 6:      # buco troppo lungo: probabilmente parte non cantata qui
                continue
            frac0 = (i - prev) / (nxt - prev)
            frac1 = (i - prev + 1) / (nxt - prev)
            times[i] = (t0 + (t1 - t0) * frac0 - 0.0, t0 + (t1 - t0) * frac1)
        out.append((times[i][0], times[i][1], tok, eol))
    return out


WEAK = {"il", "lo", "la", "i", "gli", "le", "un", "una", "uno", "di", "a", "da", "in", "con", "su", "per", "e", "o",
        "ma", "che", "come", "è", "del", "della", "al", "nel", "non", "ci", "mi", "ti", "si", "se", "ne", "tu", "io"}


def chunks(words, max_words=4, max_chars=26):
    cur = []
    for w in words:
        cur.append(w)
        text = " ".join(x[2] for x in cur)
        if w[3] or w[2][-1:] in ".!?,;:":
            yield cur
            cur = []
        elif len(cur) >= max_words or len(text) >= max_chars:
            carry = []
            while len(cur) > 1 and cur[-1][2].lower() in WEAK:
                carry.insert(0, cur.pop())
            yield cur
            cur = carry
    if cur:
        yield cur


def ass_time(t):
    t = max(0.0, t)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def esc(s):
    return s.replace("{", "(").replace("}", ")").replace("\\", "")


def write_ass(words, t0, dur, path, title, artist, accent="F2A64A"):
    seg = [(s - t0, e - t0, w, eol) for s, e, w, eol in words if s >= t0 - 0.05 and e <= t0 + dur - 0.2]
    ch = [c for c in chunks(seg)]
    hdr = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Lyr,{FONT},92,&H00FFFFFF,&H000000FF,&H00000000,&H96000000,1,0,0,0,100,100,0,0,1,5,6,5,110,170,0,1
Style: Artist,{FONT},38,&H00B0D8F0,&H000000FF,&H00000000,&H00000000,1,0,0,0,100,100,6,0,1,0,3,8,90,90,250,1
Style: Title,{FONT},84,&H00FFFFFF,&H000000FF,&H00000000,&H64000000,1,0,0,0,100,100,2,0,1,0,5,8,90,90,300,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    if artist:
        ev.append(f"Dialogue: 1,{ass_time(0)},{ass_time(dur)},Artist,,0,0,0,,{{\\fad(400,600)}}{esc(artist.upper())}")
    if title:
        ev.append(f"Dialogue: 1,{ass_time(0)},{ass_time(dur)},Title,,0,0,0,,{{\\fad(400,600)}}{esc(title.upper())}")
    AMBER, DIM, WHITE = f"&H{accent[4:6]}{accent[2:4]}{accent[0:2]}&", "&HFFFFFF&", "&HFFFFFF&"
    # testo un po' sotto il centro: lontano dalla UI in basso e dai pulsanti a destra
    pos = f"\\pos({(110 + W - 170) // 2},{int(H * 0.60)})"
    for k, c in enumerate(ch):
        start = c[0][0]
        nxt = ch[k + 1][0][0] if k + 1 < len(ch) else dur
        end = min(nxt, c[-1][1] + 0.7)
        for i, w in enumerate(c):
            ws = start if i == 0 else w[0]
            we = c[i + 1][0] if i + 1 < len(c) else end
            if we - ws < 0.02:
                continue
            parts = []
            for j, x in enumerate(c):
                t = esc(x[2].upper())
                if j < i:
                    parts.append(f"{{\\c{WHITE}\\alpha&H00&}}{t}")
                elif j == i:
                    parts.append(f"{{\\c{AMBER}\\alpha&H00&}}{t}")
                else:
                    parts.append(f"{{\\c{DIM}\\alpha&H90&}}{t}")
            pop = "\\fscx86\\fscy86\\t(0,110,\\fscx100\\fscy100)" if i == 0 else ""
            ev.append(f"Dialogue: 0,{ass_time(ws)},{ass_time(we)},Lyr,,0,0,0,,{{{pos}{pop}}}" + " ".join(parts))
    Path(path).write_text(hdr + "\n".join(ev) + "\n", encoding="utf-8")
    return len(ch)


# ----------------------------------------------------------------------------- scelta segmenti
def pick_segments(words, feat, total, dur, count, starts=None):
    if starts:
        return [s if isinstance(s, tuple) else (snap(words, s, total, dur), dur) for s in starts]
    t = np.arange(len(feat["rms"])) / FPS
    voc = np.zeros_like(t)
    for s, e, *_ in words:
        voc[(t >= s) & (t <= e + 0.25)] = 1
    # ritornello: parole che fanno parte di trigrammi presenti 2+ volte nel brano
    toks = [norm_tok(w[2]) for w in words]
    grams = {}
    for i in range(len(toks) - 2):
        grams.setdefault(tuple(toks[i:i + 3]), []).append(i)
    rep = np.zeros_like(t)
    for idx in grams.values():
        if len(idx) >= 2:
            for i in idx:
                rep[(t >= words[i][0]) & (t <= words[i + 2][1])] = 1
    n = int(dur * FPS)
    cands = []
    for s in np.arange(0, max(total - dur, 0) + 0.01, 0.5):
        a = int(s * FPS)
        sl = slice(a, a + n)
        score = feat["rms"][sl].mean() + 0.7 * voc[sl].mean() + 0.5 * rep[sl].mean()
        cands.append((score, s))
    cands.sort(reverse=True)
    chosen = []
    for score, s in cands:
        if all(abs(s - c) >= dur * 0.8 for c in chosen):
            chosen.append(s)
        if len(chosen) == count:
            break
    return sorted((snap(words, s, total, dur), dur) for s in chosen)


def snap(words, s, total, dur):
    """Fa partire il segmento all'inizio di una frase (subito prima di una parola che segue una pausa)."""
    best = None
    for i, w in enumerate(words):
        gap = w[0] - (words[i - 1][1] if i else -9)
        if abs(w[0] - s) <= 2.0 and gap >= 0.3:
            if best is None or abs(w[0] - s) < abs(best - s):
                best = w[0]
    s = (best - 0.35) if best is not None else s
    return float(np.clip(s, 0, max(total - dur, 0)))


# ----------------------------------------------------------------------------- sfondo generativo
def texture(n, beta, seed):
    rng = np.random.default_rng(seed)
    f = np.fft.fft2(rng.standard_normal((n, n)))
    k = np.sqrt(np.fft.fftfreq(n)[:, None] ** 2 + np.fft.fftfreq(n)[None, :] ** 2)
    k[0, 0] = 1
    v = np.real(np.fft.ifft2(f / k ** beta))
    return ((v - v.min()) / (v.max() - v.min())).astype(np.float32)


T = {}
YY, XX = np.mgrid[0:RH, 0:RW].astype(np.float32)


def init_textures():
    T["a"] = texture(512, 1.7, 1)
    T["b"] = texture(512, 2.0, 2)
    T["c"] = texture(512, 2.2, 3)
    T["d"] = texture(256, 1.2, 4)
    T["e"] = texture(256, 0.7, 5)


def samp(tex, x, y):
    return map_coordinates(tex, [y, x], order=1, mode="grid-wrap")


def ramp(v):
    xs = [p[0] for p in PALETTE]
    return np.stack([np.interp(v, xs, [p[1][c] for p in PALETTE]) for c in range(3)], -1)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def bg_smoke(f, seed):
    ph, rms, bass, on = f["phase"], f["rms"], f["bass"], f["onset"]
    sx, sy = XX * 0.55 + seed * 97, YY * 0.55 + seed * 53
    w1 = samp(T["b"], sx * 0.6 + ph * 9, sy * 0.6 - ph * 4) - 0.5
    w2 = samp(T["c"], sx * 0.6 - ph * 6 + 211, sy * 0.6 + ph * 7) - 0.5
    k = 150 * (0.55 + 0.9 * bass)
    v = samp(T["a"], sx + k * w1, sy + k * w2 + ph * 14)
    v = smoothstep(0.18, 0.82, v)
    # fasci di luce calda che scendono dall'alto, come una lampada sopra il pavimento
    light = np.exp(-((XX - RW * (0.5 + 0.18 * np.sin(ph * 0.4))) / (RW * 0.55)) ** 2) * (1 - YY / RH * 0.45)
    v = np.clip(v * (0.55 + 0.45 * light) * (0.62 + 0.55 * rms) + 0.18 * on * v, 0, 1)
    return ramp(v)


def bg_tiles(f, seed):
    ph, rms, bass, on = f["phase"], f["rms"], f["bass"], f["onset"]
    cx, cy = RW / 2, RH * 0.45
    ang = 0.12 * np.sin(ph * 0.15 + seed) + seed * 0.3
    zoom = 74 * (1 + 0.05 * bass) * (1 + 0.15 * np.sin(ph * 0.07))
    x, y = (XX - cx) / zoom, (YY - cy) / zoom
    u = x * np.cos(ang) - y * np.sin(ang) + ph * 0.18
    v = x * np.sin(ang) + y * np.cos(ang) + ph * 0.05
    iu, iv = np.floor(u), np.floor(v)
    fu, fv = u - iu, v - iv
    grout = smoothstep(0.0, 0.05, np.minimum(np.minimum(fu, 1 - fu), np.minimum(fv, 1 - fv)))
    h = np.sin(iu * 127.1 + iv * 311.7 + seed * 13) * 43758.5453
    h = h - np.floor(h)
    beat = int(ph * 2.3)
    hb = np.sin(iu * 63.7 + iv * 157.3 + beat * 7.1) * 24634.6345
    hb = hb - np.floor(hb)
    stain = samp(T["d"], u * 22, v * 22)
    base = 0.50 + 0.22 * h - 0.25 * stain
    glow = (hb < 0.06) * on * 0.5
    # pozza di luce che si muove + ombre morbide (le figure della copertina)
    lx = cx + RW * 0.25 * np.sin(ph * 0.21 + seed)
    ly = cy + RH * 0.18 * np.cos(ph * 0.17)
    light = np.exp(-(((XX - lx) / (RW * 0.65)) ** 2 + ((YY - ly) / (RH * 0.42)) ** 2))
    shadow = smoothstep(0.42, 0.66, samp(T["b"], XX * 0.35 + ph * 5, YY * 0.35 - ph * 3))
    val = base * grout * (0.18 + 0.95 * light * (0.7 + 0.5 * rms)) * (1 - 0.6 * shadow) + glow * grout
    return ramp(np.clip(val, 0, 1) * 0.92)


STYLES = {"smoke": bg_smoke, "tiles": bg_tiles}


# ----------------------------------------------------------------------------- stili "sad" (notte, blu freddi)
LAYERS = {}


def _disk(img, cx, cy, r, col, a, edge=2.5, rim=0.0):
    x0, x1 = int(max(cx - r - 3, 0)), int(min(cx + r + 4, RW))
    y0, y1 = int(max(cy - r - 3, 0)), int(min(cy + r + 4, RH))
    if x0 >= x1 or y0 >= y1:
        return
    d = np.sqrt((XX[y0:y1, x0:x1] - cx) ** 2 + (YY[y0:y1, x0:x1] - cy) ** 2)
    m = smoothstep(r, r - edge, d) * (1 + rim * (d / r) ** 6)
    img[y0:y1, x0:x1] += m[..., None] * np.array(col) * a


def layers(style, seed):
    key = (style, seed)
    if key in LAYERS:
        return LAYERS[key]
    rng = np.random.default_rng(seed * 101 + 7)
    L = {}
    if style == "rain":
        # luci della città fuori fuoco: canvas largo 2x e ripetibile, così lo scorrimento non mostra tagli
        from scipy.ndimage import gaussian_filter
        cols = [(255, 172, 96), (255, 196, 130), (110, 160, 255), (255, 84, 74), (220, 230, 255)]
        prob = [0.32, 0.18, 0.3, 0.1, 0.1]
        W2 = RW * 2
        gy_, gx_ = np.mgrid[0:RH, 0:W2].astype(np.float32)
        for name, n, rr, a, blur in (("far", 130, (4, 12), 0.75, 1.5), ("near", 22, (26, 60), 0.55, 4.0)):
            img = np.zeros((RH, W2, 3), np.float32)
            for _ in range(n):
                c = np.array(cols[rng.choice(5, p=prob)], np.float32)
                cx, r = rng.uniform(0, W2), rng.uniform(*rr)
                cy = RH * (0.35 + 0.6 * rng.beta(2.2, 1.6))   # più luci in basso: la strada
                av = rng.uniform(0.35, 1.0) * a
                for off in (-W2, 0, W2):
                    x0, x1 = int(max(cx + off - r - 3, 0)), int(min(cx + off + r + 4, W2))
                    y0, y1 = int(max(cy - r - 3, 0)), int(min(cy + r + 4, RH))
                    if x0 >= x1 or y0 >= y1:
                        continue
                    d = np.sqrt((gx_[y0:y1, x0:x1] - cx - off) ** 2 + (gy_[y0:y1, x0:x1] - cy) ** 2)
                    m = smoothstep(r, r - 3, d) * (0.75 + 0.35 * (d / r) ** 4)
                    img[y0:y1, x0:x1] += m[..., None] * c * av
            L[name] = gaussian_filter(img, (blur, blur, 0), mode="wrap")
        # gocce ferme sul vetro: bordo scuro + riflesso chiaro
        drop = np.zeros((RH, RW), np.float32)
        spec = np.zeros((RH, RW), np.float32)
        for _ in range(1400):
            cx, cy, r = rng.uniform(0, RW), rng.uniform(0, RH), rng.uniform(0.8, 4.2)
            x0, x1, y0, y1 = int(max(cx - r - 2, 0)), int(min(cx + r + 3, RW)), int(max(cy - r - 2, 0)), int(min(cy + r + 3, RH))
            if x0 >= x1 or y0 >= y1:
                continue
            d = np.sqrt((XX[y0:y1, x0:x1] - cx) ** 2 + (YY[y0:y1, x0:x1] - cy) ** 2)
            drop[y0:y1, x0:x1] = np.maximum(drop[y0:y1, x0:x1], smoothstep(r, r - 1.0, d))
            ds = np.sqrt((XX[y0:y1, x0:x1] - cx + r * 0.35) ** 2 + (YY[y0:y1, x0:x1] - cy + r * 0.35) ** 2)
            spec[y0:y1, x0:x1] = np.maximum(spec[y0:y1, x0:x1], smoothstep(r * 0.35, 0, ds))
        L["drop"], L["spec"] = drop, spec
        L["run"] = np.c_[rng.uniform(20, RW - 20, 9), rng.uniform(0, 1, 9), rng.uniform(0.04, 0.11, 9)]
    if style == "lamp":
        n = 1100
        L["rain"] = np.c_[rng.uniform(-200, RW, n), rng.uniform(0, RH, n), rng.uniform(900, 1500, n),
                          rng.integers(6, 16, n)]
        # figura sola, di spalle, mani in tasca, sotto il lampione
        fx, gy, h = RW * 0.42, RH * 0.865, RH * 0.155
        head = np.sqrt((XX - fx) ** 2 + ((YY - (gy - h + 11)) * 1.05) ** 2) < 12
        t = (YY - (gy - h + 20)) / (h * 0.52)
        body = (t >= 0) & (t <= 1) & (np.abs(XX - fx) < 17 + 6 * np.sin(np.clip(t, 0, 1) * 2.4))
        legs = (YY >= gy - h * 0.44) & (YY <= gy) & ((np.abs(XX - (fx - 8)) < 6) | (np.abs(XX - (fx + 8)) < 6))
        from scipy.ndimage import gaussian_filter
        fig = gaussian_filter((head | body | legs).astype(np.float32), 0.8)
        L["fig"] = fig
        L["shadow"] = gaussian_filter(((np.abs(XX - fx + (YY - gy) * 2.2) < 16) & (YY > gy) & (YY < gy + 55))
                                      .astype(np.float32), 4)
    if style == "moon":
        L["stars"] = np.c_[rng.uniform(0, RW, 160), rng.uniform(0, RH * 0.55, 160), rng.uniform(0, 6.28, 160),
                           rng.uniform(0.2, 1, 160)]
    LAYERS[key] = L
    return L


def sky_grad(top, bottom, y0=0.0, y1=1.0):
    t = np.clip((YY / RH - y0) / (y1 - y0), 0, 1)[..., None]
    return np.array(top, np.float32) * (1 - t) + np.array(bottom, np.float32) * t


def bg_rain(f, seed):
    L = layers("rain", seed)
    t, rms, bass = f["t"], f["rms"], f["bass"]
    img = sky_grad((7, 10, 20), (16, 22, 38))
    sh_far, sh_near = int(t * 4) % (2 * RW), int(t * 10) % (2 * RW)
    img += np.roll(L["far"], sh_far, axis=1)[:, :RW] * (0.7 + 0.5 * rms)
    img += np.roll(L["near"], -sh_near, axis=1)[:, :RW] * (0.6 + 0.6 * bass)
    # pioggia fuori: strisce sottili diagonali
    streak = samp(T["d"], XX * 6 + YY * 0.9, YY * 0.18 - t * 140)
    img += (smoothstep(0.78, 0.95, streak) * 26)[..., None] * np.array([0.7, 0.8, 1.0])
    # vetro: gocce che ingrandiscono la luce dietro + riflesso
    img = img * (1 + 0.9 * L["drop"])[..., None] + (L["drop"] * 7)[..., None] * np.array([0.7, 0.8, 1.0])
    img += (L["spec"] * 32)[..., None]
    # gocce che scivolano con la scia
    for x0, y0, v in L["run"]:
        y = ((y0 + v * t) % 1.25 - 0.12) * RH
        x = x0 + 3 * np.sin(y * 0.03 + x0)
        _disk(img, x, y, 3.6, (180, 195, 230), 0.55)
        a, b = int(max(y - 140, 0)), int(min(y, RH))
        if b > a:
            xs = slice(int(max(x - 3, 0)), int(min(x + 4, RW)))
            tr = np.exp(-((XX[a:b, xs] - x) / 1.2) ** 2) * np.linspace(0, 1, b - a)[:, None]
            img[a:b, xs] = img[a:b, xs] * (1 + 0.6 * tr[..., None]) + tr[..., None] * 25
    return img * np.array([0.92, 0.97, 1.08])


def bg_lamp(f, seed):
    L = layers("lamp", seed)
    t, k, rms, on = f["t"], f["k"], f["rms"], f["onset"]
    lx, ly, gy = RW * 0.70, RH * 0.20, RH * 0.865
    img = sky_grad((5, 7, 14), (15, 20, 32), 0, 0.86)
    fog = samp(T["a"], XX * 0.45 + t * 9, YY * 0.45 + t * 2)
    img += (fog * 14)[..., None] * np.array([0.6, 0.75, 1.0])
    # lampione che sfarfalla sugli attacchi
    h = np.sin(k * 12.9898) * 43758.5453
    I = (0.8 + 0.3 * rms) * (1 - 0.55 * on * ((h - np.floor(h)) > 0.45))
    dx, dy = XX - lx, YY - ly
    d = np.sqrt(dx ** 2 + dy ** 2)
    ang = np.abs(dx) / np.maximum(dy, 1)
    cone = (dy > 0) * smoothstep(0.52, 0.22, ang) * np.exp(-dy / (RH * 0.9))
    lampc = np.array([236, 196, 146])
    img += ((cone * (0.35 + 0.65 * fog) * 0.55 + np.exp(-d / 70) * 0.35 + np.exp(-(d / 14) ** 2)) * I * 160)[..., None] * lampc / 255
    # terreno bagnato + riflesso del lampione
    g = YY > gy
    rip = samp(T["c"], XX * 2.5, YY * 9 + t * 25)
    refl = np.exp(-((XX - lx) / (16 + (YY - gy) * 0.4)) ** 2) * np.exp(-(YY - gy) / 90) * smoothstep(0.35, 0.7, rip)
    ground = np.array([9, 11, 15]) + (refl * I * 170)[..., None] * lampc / 255 + (cone * I * 40)[..., None] * lampc / 255
    img = np.where(g[..., None], ground, img)
    # palo e braccio
    pole = ((np.abs(XX - (lx + 58)) < 3.5) & (YY > ly - 14) & (YY < gy + 2)) | \
           ((YY > ly - 16) & (YY < ly - 11) & (XX > lx - 4) & (XX < lx + 61)) | \
           ((np.abs(XX - lx) < 12 - (ly - YY) * 0.9) & (YY > ly - 12) & (YY < ly + 1))
    img = np.where(pole[..., None], img * 0.15 + 4, img)
    # figura e ombra
    img = img * (1 - 0.6 * L["shadow"])[..., None]
    img = img * (1 - 0.96 * L["fig"])[..., None] + (L["fig"] * 3)[..., None]
    # pioggia: visibile soprattutto dentro il cono di luce
    r = L["rain"]
    y = (r[:, 1] + r[:, 2] * t * (0.9 + 0.2 * rms)) % RH
    x = r[:, 0] + y * 0.12
    buf = np.zeros((RH, RW), np.float32)
    for j in range(16):
        yy = (y - j).astype(int)
        xx = (x - j * 0.12).astype(int)
        ok = (j < r[:, 3]) & (yy >= 0) & (yy < RH) & (xx >= 0) & (xx < RW)
        np.add.at(buf, (yy[ok], xx[ok]), 1.0 - j / 16)
    lit = 10 + 230 * cone * I
    img += (buf * lit)[..., None] * np.array([0.85, 0.88, 1.0])
    return img


def bg_moon(f, seed):
    L = layers("moon", seed)
    t, rms, bass = f["t"], f["rms"], f["bass"]
    hy = RH * 0.66
    mx, my, mr = RW * 0.36, RH * 0.27, 44
    img = sky_grad((4, 6, 14), (22, 30, 48), 0, 0.66)
    for sx, sy, ph, a in L["stars"]:
        if 0 <= int(sy) < RH:
            img[int(sy), int(sx)] += 150 * a * (0.6 + 0.4 * np.sin(t * 2 + ph))
    d = np.sqrt((XX - mx) ** 2 + (YY - my) ** 2)
    crat = samp(T["d"], XX * 3, YY * 3)
    disk = smoothstep(mr, mr - 1.5, d)
    halo = np.exp(-np.maximum(d - mr, 0) / 70) * (0.45 + 0.35 * bass)
    img += (halo * 70)[..., None] * np.array([0.75, 0.85, 1.0])
    img = img * (1 - disk[..., None]) + disk[..., None] * (np.array([214, 222, 236]) * (0.86 + 0.14 * crat)[..., None])
    # nuvole lente che passano davanti alla luna, bordi illuminati vicino alla luna
    c = smoothstep(0.48, 0.72, samp(T["a"], XX * 0.5 + t * 5 + seed * 40, YY * 1.3))
    lit = np.exp(-d / 160)
    img = img * (1 - 0.82 * c)[..., None] + (c * (10 + 90 * lit))[..., None] * np.array([0.7, 0.78, 0.95])
    # mare: colonna di luce che tremola
    sea = YY > hy
    w = 8 + (YY - hy) * 0.32
    col = np.exp(-((XX - mx) / w) ** 2)
    dz = np.maximum(YY - hy, 0)
    per = 40 / (6 + dz)                          # prospettiva: onde fitte all'orizzonte, larghe in primo piano
    rip = samp(T["e"], (XX - mx) * 0.6 * per + t * 2, 70 * np.log1p(dz / 4) - t * 5)
    spark = col * (0.08 + smoothstep(0.52, 0.66, rip)) * (0.55 + 0.5 * rms)
    water = sky_grad((14, 20, 34), (4, 6, 11), 0.66, 1.0) + (spark * 220)[..., None] * np.array([0.85, 0.9, 1.0])
    img = np.where(sea[..., None], water, img)
    img += (np.exp(-((YY - hy) / 4) ** 2) * 18)[..., None] * np.array([0.7, 0.8, 1.0])
    return img


STYLES.update({"rain": bg_rain, "lamp": bg_lamp, "moon": bg_moon})
WARM = {"smoke", "tiles"}


def finish(img, i, f, warm=True):
    rng = np.random.default_rng(i * 7919 + 17)
    # vignettatura + sbavatura calda a sinistra (light leak) sui bassi
    vig = 1 - 0.75 * (((XX / RW - 0.5) * 1.3) ** 2 + ((YY / RH - 0.47) * 1.05) ** 2)
    img = img * np.clip(vig, 0.15, 1)[..., None]
    # ombra morbida dietro testo e titolo: leggibili anche quando il fondo diventa chiaro
    band = 0.62 * np.exp(-((YY / RH - 0.60) / 0.11) ** 2) + 0.45 * np.exp(-((YY / RH - 0.08) / 0.06) ** 2)
    img = img * (1 - band)[..., None]
    leak = np.exp(-((XX / RW) / 0.18) ** 2) * (0.08 + 0.3 * f["bass"])
    img = img + leak[..., None] * (np.array([90, 46, 12]) if warm else np.array([14, 22, 46]))
    # graffi e polvere da pellicola (solo negli stili caldi)
    if not warm:
        return np.clip(img * (1 + 0.015 * rng.standard_normal()), 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        x = rng.integers(0, RW)
        img[:, x:x + 1] = img[:, x:x + 1] * 0.6 + 70
    k = rng.integers(20, 60)
    ys, xs = rng.integers(0, RH, k), rng.integers(0, RW, k)
    img[ys, xs] = img[ys, xs] * 0.3 + 140
    flick = 1 + 0.03 * rng.standard_normal()
    return np.clip(img * flick, 0, 255).astype(np.uint8)


_JOB = {}


def _init(job):
    _JOB.update(job)
    init_textures()


def _frame(i):
    feat, a = _JOB["feat"], _JOB["a"]
    k = min(a + i, len(feat["rms"]) - 1)
    f = {key: feat[key][k] for key in feat}
    f["t"], f["k"] = i / FPS + _JOB["seed"] * 37.0, i
    img = STYLES[_JOB["style"]](f, _JOB["seed"])
    return finish(img, i, f, _JOB["style"] in WARM).tobytes()


# ----------------------------------------------------------------------------- render
def render(audio, start, dur, feat, words, out, style, seed, title, artist, workers, accent="F2A64A"):
    with tempfile.TemporaryDirectory() as td:
        seg = Path(td) / "seg.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(audio),
                        "-af", f"afade=t=in:d=0.04,afade=t=out:st={dur - 1.2:.3f}:d=1.2,"
                               "loudnorm=I=-14:TP=-1.5:LRA=11", "-ar", "48000", "-ac", "2", str(seg)], check=True)
        ass = Path(td) / "lyr.ass"
        nch = write_ass(words, start, dur, ass, title, artist, accent)
        n = int(round(dur * FPS))
        vf = (f"scale={W}:{H}:flags=lanczos,noise=alls=9:allf=t,"
              f"subtitles={ass}:fontsdir={FONT_DIR},fade=t=in:d=0.25,fade=t=out:st={dur - 0.6:.3f}:d=0.6,format=yuv420p")
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                "-s", f"{RW}x{RH}", "-r", str(FPS), "-i", "-", "-i", str(seg), "-vf", vf,
                                "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-maxrate", "10M",
                                "-bufsize", "20M", "-c:a", "aac", "-b:a", "192k", "-shortest",
                                "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
        job = {"feat": feat, "a": int(round(start * FPS)), "style": style, "seed": seed}
        with Pool(workers, initializer=_init, initargs=(job,)) as pool:
            for buf in pool.imap(_frame, range(n), chunksize=8):
                enc.stdin.write(buf)
        enc.stdin.close()
        if enc.wait():
            raise SystemExit("ffmpeg ha fallito")
    return nch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio")
    ap.add_argument("-o", "--outdir", default="build")
    ap.add_argument("--lyrics", help="testo ufficiale .txt (una riga per verso): consigliato per il rap")
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--dur", type=float, default=25)
    ap.add_argument("--starts", help="inizi scelti a mano, es. 32,71.5 oppure inizio:fine, es. 47.6:72.1")
    ap.add_argument("--styles", default="smoke,tiles", help="stili a rotazione: smoke,tiles (caldi) | rain,lamp,moon (sad)")
    ap.add_argument("--title", default="")
    ap.add_argument("--artist", default="")
    ap.add_argument("--model", default="medium")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--name", help="prefisso dei file in uscita")
    ap.add_argument("--accent", help="colore della parola cantata, RRGGBB (default ambra; azzurro per gli stili sad)")
    ap.add_argument("--first", type=int, default=1, help="numero del primo short (per non sovrascrivere i precedenti)")
    args = ap.parse_args()

    audio = Path(args.audio)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    words = transcribe(audio, args.model, audio.with_suffix(".words.json"))
    print(f"whisper: {len(words)} parole")
    if args.lyrics:
        words = align_lyrics(words, Path(args.lyrics).read_text(encoding="utf-8"))
        print(f"testo allineato: {len(words)} parole")
    else:
        words = [(s, e, w, False) for s, e, w in words]
    a = ff_decode(audio, SR)
    total = len(a) / SR
    feat = features(a, SR)
    dur = min(args.dur, total)
    starts = None
    if args.starts:  # "32" (durata --dur) oppure "32:57.5" (inizio:fine)
        starts = [tuple(map(float, x.split(":"))) if ":" in x else float(x) for x in args.starts.split(",")]
        starts = [(x[0], x[1] - x[0]) if isinstance(x, tuple) else x for x in starts]
    segs = pick_segments(words, feat, total, dur, args.count, starts)
    styles = args.styles.split(",")
    name = args.name or audio.stem
    report = []
    for k, (s, dur) in enumerate(segs):
        style = styles[k % len(styles)]
        dst = out / f"{name}_short{k + args.first:02d}.mp4"
        accent = args.accent or ("F2A64A" if style in WARM else "A9CFFF")
        nch = render(audio, s, dur, feat, words, dst, style, k + 1, args.title, args.artist, args.workers, accent)
        line = f"{dst.name}: {s:.1f}s → {s + dur:.1f}s, stile {style}, {nch} righe di testo"
        print(line)
        report.append({"file": dst.name, "start": round(s, 2), "dur": dur, "style": style})
    (out / f"{name}_shorts.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
