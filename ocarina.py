"""Hummed audio -> notes -> TAS script the emulator plays on Link's ocarina.

Numbers measured in the game: see BUTTON_NOTES / BEND_PER_FULL.
"""
import json
from pathlib import Path

import numpy as np

from jukebox import FRAME, GAP_FRAMES, HERE, HOP, MIN_NOTE_FRAMES, MIN_RMS, SETTINGS, pitch_midi

TAS_FILE = Path(SETTINGS.get("tas_folder", HERE)) / "script0-1.txt"
# Switch button -> MIDI pitch it plays (Xbox LB, RB, B, X, Y)
BUTTON_NOTES = [(74, "KEY_L"), (77, "KEY_R"), (81, "KEY_A"), (83, "KEY_Y"), (86, "KEY_X")]
BEND_PER_FULL = 2.0   # left stick fully down / up = 2 semitones lower / higher
MAX_BEND = 2
LOWEST, HIGHEST = 72, 88   # C5 (L + down) .. E6 (X + up), every semitone in between
FPS = 60
NEW_NOTE = 2.0        # in_key: what one more different note costs
VOICE_FILE = Path(__file__).resolve().parent / "voice.json"   # your range, from: jukebox.py --voice
NAMES = "C C# D D# E F F# G G# A A# B".split()


def note_name(m):
    return f"{NAMES[round(m) % 12]}{round(m) // 12 - 1}"


def voice_shift():
    """Fixed transposition from the singer's range to the ocarina's (C5..E6), or None."""
    if not VOICE_FILE.exists():
        return None
    v = json.loads(VOICE_FILE.read_text())
    if v["high"] - v["low"] <= HIGHEST - LOWEST:   # whole voice fits: your lowest note -> C5
        return round(LOWEST - v["low"])
    return round((LOWEST + HIGHEST) / 2 - (v["low"] + v["high"]) / 2)   # wider voice: middles meet


def record_voice(mic_name):
    """Ask for a low, middle and high note and save them to voice.json."""
    import sounddevice as sd
    from jukebox import find_input
    idx, dev = find_input(sd, mic_name)
    sr = int(dev["default_samplerate"])
    got = {}
    for key, what in (("low", "LOWEST"), ("mid", "MIDDLE, comfortable"), ("high", "HIGHEST")):
        while True:
            input(f"\nPress Enter, then sing your {what} note as a steady 'oo' for 3 seconds...")
            a = sd.rec(int(3 * sr), samplerate=sr, channels=1, device=idx, dtype="float32")
            sd.wait()
            notes = transcribe(a[:, 0].astype(np.float64), sr)
            if notes:
                m = max(notes, key=lambda n: n[2] - n[1])[0]   # the longest steady note
                got[key] = m
                print(f"  heard {note_name(m)}")
                break
            print("  no steady note heard - try again, a bit louder")
    if not got["low"] < got["mid"] < got["high"]:
        print("Notes are not low < middle < high - run --voice again.")
        return
    VOICE_FILE.write_text(json.dumps(got))
    print(f"\nYour range {note_name(got['low'])}..{note_name(got['high'])} saved. "
          f"Your low note will play as {note_name(got['low'] + voice_shift())} on the ocarina.")


def transcribe(audio, sr, fmax=None, stats=None):
    """[(midi float, start s, end s)] of the hummed notes.

    fmax: highest pitch looked for (instrument tracks go above a voice). stats: dict that gets
    "pitched" = share of sounding moments that had one clear pitch (low = many sounds at once).
    """
    notes, cur = [], []
    st = {"start": 0, "last": 0, "quiet": 0, "lost": 0}
    win = 2 * FRAME   # longer window: low, breathy male voices need several periods
    starts = range(0, len(audio) - win, HOP)
    c = win // 2 - HOP // 2   # loudness of the window's middle: short pauses between notes show up
    loud = [np.sqrt(np.mean(audio[i + c:i + c + HOP] ** 2)) for i in starts]
    # Gate relative to how loud the singing was: a quiet or distant voice still counts.
    gate = min(MIN_RMS, max(0.002, 0.15 * float(np.percentile(loud, 95)))) if loud else MIN_RMS

    def close():
        if st["last"] + 1 - st["start"] >= MIN_NOTE_FRAMES:
            notes.append((float(np.median(cur)), st["start"] * HOP / sr, (st["last"] + 1) * HOP / sr))
        cur.clear()

    for k, i in enumerate(starts):
        if loud[k] < gate:                     # silence: ends a note quickly
            st["quiet"] += 1
            if st["quiet"] >= GAP_FRAMES and cur:
                close()
            continue
        st["quiet"] = 0
        m = pitch_midi(audio[i:i + win], sr, thresh=0.35, fmax=fmax)
        if stats is not None:
            stats["sounding"] = stats.get("sounding", 0) + 1
            stats["clear"] = stats.get("clear", 0) + (m is not None)
        if m is None:                          # voice still sounding, pitch lost for a moment
            st["lost"] += 1
            if st["lost"] > 8 and cur:
                close()
            continue
        st["lost"] = 0
        if cur and abs(m - np.median(cur)) > 0.7:
            close()
        if not cur:
            st["start"] = k
        cur.append(m)
        st["last"] = k
    if cur:
        close()
    if stats is not None:
        stats["pitched"] = stats.get("clear", 0) / max(stats.get("sounding", 0), 1)
    return join_slides(notes, loud, sr)


def join_slides(notes, loud, sr):
    """Sliding into a note is not a note of its own: join such neighbours when nothing was
    sung anew between them (a new syllable shows as a dip in loudness)."""
    out = []
    for n in notes:
        if out:
            m = out[-1]
            at = round(n[1] * sr / HOP)
            before, after = (np.median(loud[round(q[1] * sr / HOP):round(q[2] * sr / HOP)]) for q in (m, n))
            smooth = n[1] - m[2] < 0.03 and min(loud[max(at - 2, 0):at + 3]) > 0.65 * min(before, after)
            short = min(m[2] - m[1], n[2] - n[1]) < 0.12
            if smooth and abs(m[0] - n[0]) < (1.0 if short else 0.6):
                longer = max(m, n, key=lambda q: q[2] - q[1])
                out[-1] = (longer[0], m[1], n[2])
                continue
        out.append(n)
    return out


def playable(n):
    """(key, stick y) for MIDI note n, or None: nearest button at or above bent down, else bent up."""
    down = [(b, k) for b, k in BUTTON_NOTES if 0 <= b - n <= MAX_BEND]
    up = [(b, k) for b, k in reversed(BUTTON_NOTES) if 0 < n - b <= MAX_BEND]
    for b, key in down + up:
        return key, int((n - b) / BEND_PER_FULL * 32767)
    return None


def in_key(pitches):
    """Hummed pitches -> whole semitones, pulled towards the key the hum is in.

    Nobody hums exactly: the same note comes out as 50.4 and 51.0. Plain rounding would make two
    notes of it. So look for the smallest set of notes that explains the hum, preferring the
    seven notes of one key.
    """
    p = np.array(pitches, float)
    best = None
    for off in np.arange(-0.5, 0.5, 0.1):                       # how sharp or flat the singer is
        near = np.unique(np.concatenate([np.round(p - off) + d for d in (-1, 0, 1)]))
        miss = ((p - off)[:, None] - near) ** 2 / (2 * 0.35 ** 2)   # 0.35 semitone: usual error
        for root in range(12):
            outside = ~np.isin((near - root) % 12, (0, 2, 4, 5, 7, 9, 11))
            price = NEW_NOTE + 3.0 * outside                    # each different note has to pay off
            used = np.unique(miss.argmin(axis=1))
            total = miss[:, used].min(axis=1).sum() + price[used].sum()
            while len(used) > 1:                                # drop notes while that is cheaper
                fewer = [np.delete(used, i) for i in range(len(used))]
                costs = [miss[:, u].min(axis=1).sum() + price[u].sum() for u in fewer]
                if min(costs) >= total:
                    break
                total, used = min(costs), fewer[int(np.argmin(costs))]
            if best is None or total < best[0] - 1e-9:
                best = total, near[used][miss[:, used].argmin(axis=1)]
    return [int(n) for n in best[1]]


def fit(pitches, shift="voice"):
    """Round to semitones (in the singer's own tuning) and transpose into the ocarina range.

    With a saved voice range the transposition stays near that fixed shift, so singing lower
    always sounds lower; it moves by at most an octave, only to fit more notes.
    """
    if shift == "voice":
        shift = voice_shift()
    p = np.array(pitches)
    off = float(np.median(p - np.round(p)))
    p = np.round(p - off).astype(int)
    # Lowest key the ocarina can play the most notes in: it cannot go below C5.
    fits = lambda t: sum(playable(n + t) is not None for n in p)
    if shift is None:
        best = max(range(-48, 49), key=lambda t: (fits(t), -t))
    else:
        best = max(range(shift - 12, shift + 13), key=lambda t: (fits(t), -abs(t - shift)))
    out = []
    for n in p + best:
        n = int(n)
        out.append(min(max(n, LOWEST), HIGHEST))   # melody wider than the ocarina: closest note
    return out


def match_song(notes, songs, tol=1.2):
    """Best (name, window of notes, song pitches for the ocarina) the hum follows, or None.

    songs: [(name, file, midi)] from songs.txt. The hum may hold the whole song (a few extra
    sounds around it are skipped) or, for a long song, any stretch of at least 5 of its notes.
    Songs written in ocarina buttons play exactly; others are fitted like a hum.
    """
    best, best_err = None, tol
    hum = np.array([n[0] for n in notes])
    for name, _, want in songs:
        want = np.array(want)
        k = len(want)
        if len(hum) >= k:     # whole song inside the hum, and most of it: else it is another tune
            if k < 0.6 * len(hum):
                continue
            pairs = [(notes[i:i + k], want, hum[i:i + k]) for i in range(len(hum) - k + 1)]
        elif len(hum) >= 5:   # the hum is a stretch of a longer song
            pairs = [(notes, want[i:i + len(hum)], hum) for i in range(k - len(hum) + 1)]
        else:
            continue
        for window, part, h in pairs:
            err = float(np.max(np.abs(np.diff(h) - np.diff(part))))
            if err <= best_err:
                exact = all(any(m == b for b, _ in BUTTON_NOTES) for m in part)
                best, best_err = (name, window, [int(m) for m in part] if exact else fit(part)), err
    return best


def extract_melody(path, seconds=40):
    """Melody of an audio file as semitone numbers, or (None, why) if it is not one clear line."""
    import soundfile as sf
    a, sr = sf.read(str(path), dtype="float64")
    a = a.mean(axis=1) if a.ndim > 1 else a
    a = a[:int(seconds * sr)]
    stats = {}
    notes = transcribe(a / max(np.abs(a).max(), 1e-9) * 0.5, sr, fmax=2500, stats=stats)
    if len(notes) < 5:
        return None, f"only {len(notes)} clear notes"
    if stats["pitched"] < 0.85:   # a solo line is ~95%+; chords and drums pull it down
        return None, f"many sounds at once ({stats['pitched']:.0%} clear)"
    p = np.array([n[0] for n in notes[:24]])
    off = float(np.median(p - np.round(p)))
    return [int(x) for x in np.round(p - off)], f"{len(p)} notes, {stats['pitched']:.0%} clear"


def add_song(file_name, midi, how):
    """Append a learned song to my_songs.txt."""
    from jukebox import SONGS_DIR
    with open(SONGS_DIR / "my_songs.txt", "a", encoding="utf-8") as f:
        f.write(f"\n{file_name} = {' '.join(map(str, midi))}   # {how}")

def tas_lines(notes, pitches=None):
    """notes: [(midi, start, end)] -> TAS lines, one per frame. pitches: exact ones to use instead."""
    pitches = pitches or fit(in_key([n[0] for n in notes]))
    frames = [("NONE", 0)] * 10
    for n, (_, s, e) in zip(pitches, notes):
        key, y = playable(n)
        # counted from the first note, so rounding to frames does not slow the tune down
        begin, end = (10 + round((t - notes[0][1]) * FPS) for t in (s, e))
        frames += [("NONE", 0)] * (begin - len(frames))
        while len(frames) > 10 and any(k != "NONE" for k, _ in frames[-3:]):   # release so repeats re-sound
            frames.append(("NONE", 0))
        frames += [(key, y)] * max(6, end - len(frames))
    frames += [("NONE", 0)] * 18
    return [f"{i} {k} 0;{y} 0;0" for i, (k, y) in enumerate(frames)]


def play_track(notes):
    """Write the TAS for a track's notes (track.py): pitches are already in the ocarina's range."""
    TAS_FILE.write_text("\n".join(tas_lines(notes, [n[0] for n in notes])) + "\n")


def play(notes, songs=()):
    """Write the TAS; returns the name of the known song played, or None for the hum itself.

    The user starts it with Ctrl+F6, Ctrl+F5: Fritchii ignores simulated keys.
    """
    hit = match_song(notes, songs)
    lines = tas_lines(hit[1], hit[2]) if hit else tas_lines(notes)
    TAS_FILE.write_text("\n".join(lines) + "\n")
    return hit[0] if hit else None

def selftest():
    sr = 48000
    rng = np.random.default_rng(2)
    melody = [60, 62, 64, 60, 60, 62, 64, 60, 64, 65, 67, 66]   # has repeats and an F#
    shift = 0.35                                                # singer slightly sharp
    parts = [np.zeros(sr // 4)]
    for m in melody:
        f = 440 * 2 ** ((m + shift + rng.uniform(-0.25, 0.25) - 69) / 12)
        t = np.arange(int(sr * 0.3)) / sr
        parts += [sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3)) * 0.2, np.zeros(int(sr * 0.1))]
    audio = np.concatenate(parts) + rng.normal(0, 0.002, sum(map(len, parts)))
    notes = transcribe(audio, sr)
    assert len(notes) == len(melody), f"heard {len(notes)} notes, sang {len(melody)}"
    got = fit([n[0] for n in notes], shift=None)
    assert fit([n[0] for n in notes], shift=17)[0] == 77   # voice shift kept when everything fits
    assert fit([n[0] for n in notes], shift=12)[0] == 72   # F#5 is playable: no need to move
    assert np.diff(got).tolist() == np.diff(melody).tolist(), got   # intervals kept exactly
    assert all(playable(n) for n in got)
    lines = tas_lines(notes)
    assert all(l.split()[1] in {"NONE"} | {k for _, k in BUTTON_NOTES} for l in lines)
    assert [n for n in range(60, 100) if playable(n)] == list(range(LOWEST, HIGHEST + 1))
    assert playable(78) == ("KEY_R", 16383) and playable(88) == ("KEY_X", 32767)   # as in the videos
    assert playable(79) == ("KEY_A", -32767)   # down-bend, measured here, wins when both exist
    assert fit([60, 80], shift=12) == [72, 88]   # too wide: ends clipped to the range
    for n in range(LOWEST, HIGHEST + 1):       # mapping matches the measured buttons
        p = playable(n)
        if p:
            b = dict((k, v) for v, k in BUTTON_NOTES)[p[0]]
            assert abs(b + p[1] / 32767 * BEND_PER_FULL - n) < 0.01
    quick = [(74, i * 0.2, i * 0.2 + 0.19) for i in range(50)]   # fast repeats: in time, all re-struck
    keys = [l.split()[1] for l in tas_lines(quick, [74] * 50)]
    assert sum(a == "NONE" != b for a, b in zip(keys, keys[1:])) == 50 and len(keys) < 10 * FPS + 45
    # one tune hummed 100 times, each note up to ~half a semitone off: the key must help
    plain = close = 0
    for _ in range(100):
        hum = np.array(melody[:11]) + rng.normal(0, 0.3, 11) + rng.uniform(-0.5, 0.5)
        off = np.median(hum - np.round(hum))
        for got_, name in ((np.round(hum - off), "plain"), (np.array(in_key(hum)), "key")):
            right = max(np.mean(got_ - t == melody[:11]) for t in range(-2, 3))
            if name == "plain":
                plain += right / 100
            else:
                close += right / 100
    assert close > 0.9 and close > plain + 0.05, (plain, close)
    even, dip = [0.1] * 40, [0.1] * 14 + [0.02] * 2 + [0.1] * 24
    slide = [(50.3, 0.2, 0.3), (51.1, 0.3, 0.8)]
    assert join_slides(slide, even, HOP * 50) == [(51.1, 0.2, 0.8)]      # slid into: one note
    assert join_slides(slide, dip, HOP * 50) == slide                    # a new syllable: two
    assert len(join_slides([(50, 0, 0.3), (52, 0.3, 0.6)], even, HOP * 50)) == 2
    from jukebox import load_songs
    songs = load_songs(need_files=False)
    assert match_song(notes, songs) is None                 # a free melody stays the hum
    lull = [(m - 14.3 + rng.uniform(-0.4, 0.4), j * 0.5, j * 0.5 + 0.4)   # lullaby, low and off-key
            for j, m in enumerate([60, 71, 74, 69, 71, 74, 69])]       # with a stray note first
    name, window, exact = match_song(lull, songs)
    assert name == "Zelda's Lullaby" and window == lull[1:], name
    keys = [l.split()[1] for l in tas_lines(window, exact)]
    assert [k for i, k in enumerate(keys) if k != "NONE" and keys[i - 1] == "NONE"] == \
        ["KEY_Y", "KEY_X", "KEY_A", "KEY_Y", "KEY_X", "KEY_A"]
    print(f"Ocarina self-test passed: {len(notes)} notes -> {got}; lullaby recognized")


if __name__ == "__main__":
    selftest()
