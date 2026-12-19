"""Audio track -> the notes of its main melody, ready for Link's ocarina.

  python track.py FILE      analyze one file and print the notes
  python track.py           self-test on synthesized music

Two neural networks in models/ (they run on this PC): Kim_Vocal_2 takes the voice out of the
music, Basic Pitch (nmp) hears every note sounding at once. Where somebody sings, the melody is
the voice; elsewhere it is the top line of the music.

The result is kept beside the track as "<file>.notes.json": {"version", "notes"}, notes being
[[midi, start s, end s], ...] already in the ocarina's range.
"""
import json
import sys
from pathlib import Path

import numpy as np

from ocarina import HIGHEST, LOWEST, note_name

MODELS = Path(__file__).resolve().parent / "models"
VERSION = 2                                 # raise when the analysis changes: tracks are redone
SR = 44100                                  # what the voice model works at
MIN_NOTE = 0.1                              # s: shorter blips are not notes
HIGH = 0.5                                  # how strongly the top voice of the music is preferred
MAX_PAUSE = 2.0                             # s: long breaks are shortened to this
FPS = 22050 / 256                           # time steps per second of the note model


def network(name):
    import onnxruntime
    return onnxruntime.InferenceSession(str(MODELS / name), providers=["CPUExecutionProvider"])


def resample(a, sr, to):
    """Band-limited resampling of (samples, channels) through the spectrum."""
    if sr == to:
        return a
    n = round(len(a) * to / sr)
    spec = np.fft.rfft(a, axis=0)[:n // 2 + 1]
    return (np.fft.irfft(spec, n, axis=0) * (n / len(a))).astype(np.float32)


def voice(a):
    """The singing alone, from stereo at 44.1 kHz."""
    n, hop, bins, frames = 7680, 1024, 3072, 256      # fixed by the model
    net, win = network("Kim_Vocal_2.onnx"), np.hanning(n + 1)[:-1]
    size, edge = hop * (frames - 1), n // 2            # samples per chunk; its edges are unreliable
    step = size - 2 * edge
    padded = np.pad(a, ((edge, size), (0, 0)))
    out = np.zeros_like(a)
    for at in range(0, len(a), step):
        chunk = np.pad(padded[at:at + size], ((n // 2, n // 2), (0, 0)), "reflect")
        cut = np.lib.stride_tricks.sliding_window_view(chunk, n, axis=0)[::hop]      # frames, 2, n
        spec = np.fft.rfft(cut * win)[:, :, :bins].transpose(1, 2, 0)                # 2, bins, frames
        x = np.stack([spec[0].real, spec[0].imag, spec[1].real, spec[1].imag]).astype(np.float32)
        x[:, :3] = 0
        y = net.run(None, {"input": x[None]})[0][0]
        full = np.zeros((2, n // 2 + 1, frames), complex)
        full[0, :bins], full[1, :bins] = y[0] + 1j * y[1], y[2] + 1j * y[3]
        pieces = np.fft.irfft(full.transpose(2, 0, 1), n) * win
        total, norm = np.zeros((len(chunk), 2)), np.zeros(len(chunk))
        for k, piece in enumerate(pieces):
            total[k * hop:k * hop + n] += piece.T
            norm[k * hop:k * hop + n] += win ** 2
        good = (total / np.maximum(norm, 1e-8)[:, None])[n // 2 + edge:n // 2 + edge + step]
        out[at:at + step] = good[:len(a) - at]
    return out


def hear(a):
    """Basic Pitch: (how much each piano key sounds, how much it was just struck), time x 88 keys."""
    net = network("nmp.onnx")
    mono = resample(a.mean(axis=1, keepdims=True), SR, 22050)[:, 0]
    mono = mono / max(np.abs(mono).max(), 1e-6) * 0.7
    size, over = 43844, 30                  # samples per window; overlapping time steps
    hop = (172 - over) * 256                # exactly the steps kept, so time does not drift
    padded = np.concatenate([np.zeros(over // 2 * 256, np.float32), mono])
    sound, struck = [], []
    for i in range(0, len(padded), hop):
        x = padded[i:i + size]
        x = np.pad(x, (0, size - len(x))).astype(np.float32)[None, :, None]
        s, o = net.run(["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
                       {"serving_default_input_2:0": x})
        sound.append(s[0, over // 2:-(over // 2)])
        struck.append(o[0, over // 2:-(over // 2)])
    n = int(len(mono) / 256)
    return np.concatenate(sound)[:n], np.concatenate(struck)[:n]


def events(sound, struck):
    """Single notes: [(midi, first step, last step, strength)]."""
    found = []
    for key in range(27, 76):               # C3..C7
        s, o = sound[:, key], struck[:, key]
        on, k = None, 0
        for k in range(len(s) + 1):
            alive = k < len(s) and s[k] > 0.3
            hit = alive and o[k] > 0.4 and o[k] >= o[max(0, k - 3):k + 4].max()
            if on is not None and (not alive or (hit and k - on > 5)):
                if (k - on) / FPS >= 0.06:
                    found.append((key + 21, on, k, float(s[on:k].mean())))
                on = None
            if alive and on is None:
                on = k
    return found


def top_line(found, high):
    """One note at a time: the chain of notes, each taken from its start, that is strong, high
    and smooth. high: how much an octave up counts (1 = as much as full strength)."""
    real = []
    for n, s, e, power in sorted(found, key=lambda x: (x[1], x[0])):
        together = [q for q in found if q[1] < e and q[2] > s]
        loud = np.median([q[3] for q in together])
        # an overtone looks like a weaker note an octave or so above a stronger one
        ghost = any(n - m in (12, 19, 24, 28, 31) and a <= s + 5 and b > s and p > power * 1.3
                    for m, a, b, p in together)
        if power > 0.6 * loud and not ghost:
            real.append((n, s, e, power))
    if not real:
        return []
    rate = [max(0.02, p - 0.1 + high * (n - 60) / 12) for n, _, _, p in real]
    total, came = [0.0] * len(real), [-1] * len(real)
    for j, (n, s, _, _) in enumerate(real):
        for i in range(j - 1, -1, -1):
            m, a, b, _ = real[i]
            if s - a < MIN_NOTE * FPS:
                continue
            gain = total[i] + rate[i] * (min(b, s) - a) / FPS - min(abs(n - m) * 0.004, 0.06)
            if gain > total[j]:
                total[j], came[j] = gain, i
            if s - a > 20 * FPS:            # older notes cannot win any more
                break
    final = [t + r * (e - s) / FPS for t, r, (_, s, e, _) in zip(total, rate, real)]
    k, chain = int(np.argmax(final)), []
    while k >= 0:
        chain.append(real[k])
        k = came[k]
    chain = chain[::-1]
    ends = [c[1] for c in chain[1:]] + [1 << 30]
    return [(n, s / FPS, min(e, nxt) / FPS) for (n, s, e, _), nxt in zip(chain, ends)
            if min(e, nxt) - s >= MIN_NOTE * FPS]


def sung_line(a):
    """Notes of a single voice: the path through time whose overtones add up best."""
    n, hop = 4096, SR // 50
    grid = np.arange(45, 86, 0.2)           # A2..D6
    padded = np.pad(a.mean(axis=1), n // 2)
    cut = np.lib.stride_tricks.sliding_window_view(padded, n)[:len(a):hop]
    mags = np.concatenate([np.abs(np.fft.rfft(cut[i:i + 500] * np.hanning(n)))[:, :int(5000 * n / SR)]
                           for i in range(0, len(cut), 500)])
    mags = np.sqrt(mags).astype(np.float32)  # quiet overtones count too
    score = np.zeros((len(mags), len(grid)), np.float32)
    for h in range(1, 9):
        pos = 440 * 2 ** ((grid - 69) / 12) * h * n / SR
        ok = pos < mags.shape[1] - 1
        lo = pos[ok].astype(int)
        frac = (pos[ok] - lo).astype(np.float32)
        score[:, ok] += 0.8 ** (h - 1) * (mags[:, lo] * (1 - frac) + mags[:, lo + 1] * frac)
    score -= np.median(score, axis=1, keepdims=True)
    score /= np.percentile(score.max(axis=1), 90) + 1e-9
    jump = -np.minimum(np.abs(grid[:, None] - grid[None, :]) * 0.12, 0.8).astype(np.float32)
    best, back = score[0], np.empty((len(score), len(grid)), np.int16)
    for k in range(1, len(score)):
        step = best[:, None] + jump
        back[k] = step.argmax(axis=0)
        best = step.max(axis=0) + score[k]
    path = np.empty(len(score), int)
    path[-1] = best.argmax()
    for k in range(len(score) - 1, 0, -1):
        path[k - 1] = back[k, path[k]]
    pitch, power = grid[path], score[np.arange(len(score)), path]
    # the singer's own tuning, so notes round to the right semitone
    pitch = pitch - np.angle(np.mean(np.exp(2j * np.pi * pitch[power > 0.3]))) / (2 * np.pi)
    # vibrato swings around the note: its middle over one swing (~0.2 s) is the note
    pitch = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(pitch, 5, "edge"), 11), axis=1)
    notes, start, cur = [], 0, None
    for k in range(len(pitch) + 1):
        on = k < len(pitch) and power[k] > 0.25
        new = on and cur is not None and (
            abs(pitch[k] - cur) > 0.7 or (k - start > 7 and power[k] > 2 * power[k - 4:k].min()))
        if cur is not None and (not on or new):
            if (k - start) * hop / SR >= MIN_NOTE:
                notes.append((round(float(np.median(pitch[start:k]))), start * hop / SR, k * hop / SR))
            cur = None
        if on and cur is None:
            start, cur = k, round(pitch[k])
    return notes


def split_repeats(notes, found):
    """Cut a held note where the note model hears the same pitch struck again ("ay-ay-ay")."""
    out = []
    for n, s, e in notes:
        for at in sorted(a / FPS for m, a, _, _ in found if abs(m - n) <= 1):
            if s + MIN_NOTE < at < e - MIN_NOTE:
                out.append((n, s, at - 0.03))
                s = at
        out.append((n, s, e))
    return out


def close_gaps(on, steps):
    """Fill the pauses shorter than this many steps."""
    on = on.copy()
    edge = np.flatnonzero(on)
    for a, b in zip(edge, edge[1:]):
        if b - a < steps:
            on[a:b] = True
    return on


def loudness(a):
    """RMS over about half a second around each time step."""
    power = np.cumsum(np.concatenate([[0.0], (a.astype(float) ** 2).mean(axis=1)]))
    at = (np.arange(int(len(a) / SR * FPS) + 1) / FPS * SR).astype(int)
    lo, hi = np.maximum(at - SR // 4, 0), np.minimum(at + SR // 4, len(a))
    return np.sqrt(np.maximum(power[hi] - power[lo], 0) / np.maximum(hi - lo, 1))


def melody(a, sr):
    """[(midi, start s, end s)] of the main melody, in the track's own key."""
    a = resample(np.repeat(a, 2, axis=1) if a.shape[1] == 1 else a[:, :2], sr, SR)
    sung = voice(a)
    whole = loudness(a)
    share = np.where(whole > 0.02 * whole.max(), loudness(sung) / np.maximum(whole, 1e-6), 0)
    # instruments leak into the voice a little: real singing dominates somewhere in the track
    singing = (share > 0.35) & (loudness(sung) > 0.1 * loudness(sung).max()) & (np.percentile(share, 90) > 0.6)
    singing = close_gaps(singing, 4 * FPS)  # instruments take over only in real breaks
    notes = []
    for want in (True, False):
        if (singing == want).mean() > 0.02:
            for n, s, e in split_repeats(sung_line(sung), events(*hear(sung))) if want else top_line(events(*hear(a)), HIGH):
                if singing[min(int((s + e) / 2 * FPS), len(singing) - 1)] == want:
                    notes.append((n, s, e))
    notes.sort(key=lambda x: x[1])
    # where the voice and the music meet, a note ends when the next begins
    ends = [x[1] for x in notes[1:]] + [float("inf")]
    return [(n, s, min(e, nxt)) for (n, s, e), nxt in zip(notes, ends) if min(e, nxt) - s >= MIN_NOTE]


def legato(notes):
    """Hold each note up to the next one (0.4 s at most): a piano fades out, an ocarina would gape."""
    starts = [x[1] for x in notes[1:]]
    return [[n, s, round(max(e, min(e + 0.4, nxt - 0.05)), 3)]
            for (n, s, e), nxt in zip(notes, starts + [0])]


def to_ocarina(notes):
    """Move the melody to the key the ocarina plays best; stray notes go an octave up or down."""
    fits = lambda t: sum(e - s for n, s, e in notes if LOWEST <= n + t <= HIGHEST)
    shift = max(range(-24, 49), key=lambda t: (round(fits(t), 3), -abs(t % 12), -abs(t - 12)))
    out, removed, last = [], 0.0, None
    for n, s, e in notes:
        n += shift
        while n < LOWEST:
            n += 12
        while n > HIGHEST:
            n -= 12
        if last is not None:
            removed += max(0.0, s - last - MAX_PAUSE)
        last = e
        out.append([n, round(s - removed, 3), round(e - removed, 3)])
    return legato(out)


def saved_notes(path):
    """Notes kept from an earlier analysis by this version, or None."""
    saved = path.with_name(path.name + ".notes.json")
    if saved.exists():
        old = json.loads(saved.read_text())
        if isinstance(old, dict) and old.get("version") == VERSION:
            return old["notes"]
    return None


def analyze(path):
    """Notes of an audio file for the ocarina; made once, then read from the .notes.json beside it."""
    notes = saved_notes(path)
    if notes is not None:
        return notes
    import soundfile as sf
    a, sr = sf.read(str(path), dtype="float32", always_2d=True)
    notes = to_ocarina(melody(a, sr)) if len(a) > sr and np.abs(a).max() > 1e-4 else []
    path.with_name(path.name + ".notes.json").write_text(json.dumps({"version": VERSION, "notes": notes}))
    return notes


def accuracy(found, truth):
    """Share of the true melody's time where the found note is the same (in the same key)."""
    at = lambda notes, t: next((n for n, s, e in notes if s <= t < e), None)
    times = [t for n, s, e in truth for t in np.arange(s + 0.04, e - 0.04, 0.02)]
    return float(np.mean([at(found, t) == at(truth, t) for t in times]))


def tones(notes, length, amp, harmonics, decay=0.0, vibrato=0.0):
    out = np.zeros(int(length * SR))
    for n, s, e in notes:
        x = np.arange(int((e - s) * SR)) / SR
        ph = 2 * np.pi * np.cumsum(440 * 2 ** ((n + vibrato * np.sin(34 * x) - 69) / 12)) / SR
        y = sum(np.sin(h * ph) * w for h, w in enumerate(harmonics, 1)) * np.exp(-decay * x)
        y *= np.minimum(1, np.minimum(x / 0.005, (e - s - x) / 0.03))
        i = int(s * SR)
        out[i:i + len(y)] += amp * y
    return out


def selftest():
    pitches = [64, 64, 67, 69, 67, 64, 62, 60, 62, 64, 64, 62, 64, 67, 72, 71, 67, 69, 69, 67, 64, 60]
    beats = [1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 3, 1, 1, 2, 1, 1, 1, 1, 2, 1, 3]
    starts = np.cumsum([0] + beats) * 0.3 + 0.5
    truth = [(n, s, e - 0.04) for n, s, e in zip(pitches, starts, starts[1:])]
    length = starts[-1] + 0.5
    # piano: the tune in the right hand over a broken-chord left hand
    left = [([36, 43, 48, 52, 55, 52, 48, 43][k % 8] + [0, -3, 5, 7][k // 8 % 4], t, t + 0.4)
            for k, t in enumerate(np.arange(0.5, starts[-1] - 0.4, 0.2))]
    high = [(n + 12, s, e) for n, s, e in truth]
    strings = [0.75 ** h for h in range(9)]
    mix = tones(high, length, 0.2, strings, 2) + tones(left, length, 0.16, strings, 3)
    got = accuracy(melody(mix[:, None], SR), high)
    assert got > 0.85, f"piano: only {got:.0%} of the melody"
    # a low, wavering voice as it comes out of the voice separation
    low = [(n - 12, s, e) for n, s, e in truth]
    alone = tones(low, length, 0.2, [.6, 1, .8, .5, .3, .2], vibrato=0.4)
    alone += np.random.default_rng(1).normal(0, 0.004, len(alone))
    found = sung_line(np.repeat(alone[:, None], 2, axis=1))
    sung = accuracy(found, low)
    assert sung > 0.9 and abs(len(found) - len(low)) <= 4, f"voice: {sung:.0%}, {len(found)} notes"
    assert split_repeats([(65, 1.0, 2.0)], [(65, int(1.5 * FPS), 200, 1.0)])[1][0] == 65
    assert close_gaps(np.array([1, 0, 0, 1, 0, 0, 0, 0, 1], bool), 4).sum() == 5
    quiet = np.random.default_rng(1).normal(0, 1e-5, SR * 2)[:, None]
    assert isinstance(melody(quiet, SR), list)
    ready = to_ocarina([(50, 0, 1), (60, 1, 2), (84, 9, 10)])       # wider than the ocarina, long pause
    assert all(LOWEST <= n <= HIGHEST for n, _, _ in ready) and ready[2][1] == 2 + MAX_PAUSE, ready
    assert legato([[72, 0, 0.1], [74, 0.3, 0.4], [76, 2, 3]]) == [[72, 0, 0.25], [74, 0.3, 0.8], [76, 2, 3]]
    print(f"Track self-test passed: piano {got:.0%}, voice {sung:.0%} of the melody")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for n, s, e in analyze(Path(sys.argv[1])):
            print(f"{s:6.2f}s  {note_name(n):4} {e - s:.2f}s")
    else:
        selftest()
