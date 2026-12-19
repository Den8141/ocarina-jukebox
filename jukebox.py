"""Ocarina jukebox: hum into the mic beside the emulator (it only reads the mic).

Ctrl+Alt+R - start recording; press again to stop. What happens then depends on the mode:
  mode 1 OCARINA: Link plays what you hummed (a known ocarina song: its exact notes);
                  in the emulator press Ctrl+F6, Ctrl+F5 (take the ocarina out first).
  mode 2 TRACKS:  type a track's number in this window and Enter: Link plays its melody
                  (again Ctrl+F6, Ctrl+F5). Humming a known song plays its audio file.
  mode 3 GAME SONGS: type the number of a song from the game and Enter: Link plays it exactly.
Ctrl+Alt+T - switch mode, Ctrl+Alt+S - stop the track, Ctrl+C in this window - quit.
Put audio files in songs/: the notes are worked out at start and on switching to mode 2
(track.py). To also recognize a new song by humming: Ctrl+Alt+L, hum it, Ctrl+Alt+L.

  python jukebox.py              listen (mic: the one chosen in configure.py)
  python jukebox.py --mic NAME   another mic (part of its name)
  python jukebox.py --list       list audio devices
  python jukebox.py --selftest   check recognition on synthesized melodies
  python jukebox.py --voice      record your low / middle / high note (voice.bat)
"""
import argparse
import ctypes
import ctypes.wintypes
import json
import sys
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SONGS_DIR = HERE / "songs"
SETTINGS_FILE = HERE / "settings.json"      # written by configure.py
SETTINGS = json.loads(SETTINGS_FILE.read_text(encoding="utf-8")) if SETTINGS_FILE.exists() else {}
# Ocarina buttons -> the MIDI pitch they play in this game (A = D5 ... C-up = D6, measured)
BUTTONS = {"A": 74, "v": 77, ">": 81, "<": 83, "^": 86}
AUDIO = (".mp3", ".ogg", ".wav", ".flac")

FRAME = 2048          # analysis window
HOP = 1024            # new samples per step (~21 ms at 48 kHz)
MIN_RMS = 0.01        # quieter than this = silence
MIN_NOTE_FRAMES = 4   # ~85 ms: shorter blips are not notes
GAP_FRAMES = 2        # silence that splits two equal notes
FMAX = 1000           # highest pitch looked for (Hz); voices stay below


def load_songs(path=None, need_files=True):
    """Lines 'file.mp3 = < ^ > < ^ >' (ocarina buttons) or 'file.mp3 = 45 47 49' (semitones).

    Returns [(name, file, midi notes)].
    """
    songs = []
    paths = [path] if path else [SONGS_DIR / "songs.txt", SONGS_DIR / "my_songs.txt"]
    for line in "\n".join(p.read_text(encoding="utf-8-sig") for p in paths if p.exists()).splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        file, _, notes = line.partition("=")
        file, keys = file.strip(), notes.split()
        if all(k in BUTTONS for k in keys):
            midi = [BUTTONS[k] for k in keys]
        elif all(k.lstrip("-").isdigit() for k in keys):
            midi = [int(k) for k in keys]
        else:
            midi = []
        if len(midi) < 3:
            print(f"  skipped '{line}': notes must be {' '.join(BUTTONS)} or numbers, at least 3")
            continue
        if need_files and not (SONGS_DIR / file).exists():
            continue  # no track for it yet: fine, the ocarina recorder does not need one
        songs.append((Path(file).stem, SONGS_DIR / file, midi))
    return songs


def pitch_midi(frame, sr, thresh=0.15, fmax=None):
    """YIN pitch of one frame as a (fractional) MIDI note, or None if unvoiced."""
    w = len(frame) // 2
    n = 1 << (2 * len(frame) - 1).bit_length()
    r = np.fft.irfft(np.conj(np.fft.rfft(frame[:w], n)) * np.fft.rfft(frame, n), n)[:w]
    sq = np.concatenate(([0.0], np.cumsum(frame * frame)))
    e_tau = sq[w:w + w] - sq[:w]                      # energy of frame[tau:tau+w]
    d = sq[w] + e_tau - 2 * r
    d[0] = 0
    cmnd = d[1:] * np.arange(1, w) / np.maximum(np.cumsum(d[1:]), 1e-12)
    fmax = fmax or FMAX
    lo = int(sr / fmax)
    below = np.nonzero(cmnd[lo:] < thresh)[0]
    if not len(below):
        return None
    t = lo + below[0]
    while t + 1 < len(cmnd) and cmnd[t + 1] < cmnd[t]:
        t += 1
    tau = t + 1
    if 0 < t < len(cmnd) - 1:                         # parabolic refinement
        a, b, c = cmnd[t - 1], cmnd[t], cmnd[t + 1]
        tau += 0.5 * (a - c) / max(a - 2 * b + c, 1e-12)
    f = sr / tau
    return 69 + 12 * np.log2(f / 440) if 50 < f < fmax else None  # 50 Hz: deep bass voices


def hotkeys(state):
    """Global hotkeys, so they work while the game has focus."""
    user32 = ctypes.windll.user32
    mods = 0x0002 | 0x0001 | 0x4000                     # Ctrl | Alt | no-repeat
    for hk_id, vk in ((1, ord("T")), (2, ord("S")), (3, ord("R")), (4, ord("L"))):
        if not user32.RegisterHotKey(None, hk_id, mods, vk):
            print(f"  hotkey Ctrl+Alt+{chr(vk)} is taken by another program")
    msg = ctypes.wintypes.MSG()
    while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
        if msg.message == 0x0312:                       # WM_HOTKEY
            if msg.wParam == 1:
                order = list(MODES)
                state["mode"] = order[(order.index(state["mode"]) + 1) % len(order)]
                print(MODES[state["mode"]])
                state["list"] = state["mode"] != "ocarina"
            elif msg.wParam == 2:
                state["stop"] = True
            elif msg.wParam in (3, 4):
                what = "play" if msg.wParam == 3 else "learn"
                if what == "learn" and not state["pending"] and not state["rec"]:
                    print("No new song waits to be learned (add an audio file to songs\\ and restart)")
                    continue
                state["rec"] = None if state["rec"] else what
                key = "R" if what == "play" else "L"
                print(f"Recording... (Ctrl+Alt+{key} to stop)" if state["rec"] else "Recording stopped")


MODES = {"ocarina": "Mode 1: OCARINA - Link plays what you hum (a known ocarina song exactly)",
         "track": "Mode 2: TRACKS - Link plays the track you choose from songs\\",
         "game": "Mode 3: GAME SONGS - Link plays the song of the game you choose"}


def read_numbers(state):
    """Track numbers typed in this window."""
    for line in sys.stdin:
        if line.strip():
            state["pick"] = line.strip()


def analyze_tracks():
    """[(file, notes)] of every audio file in songs/; new ones are analyzed and saved."""
    import track
    found = []
    for f in sorted(SONGS_DIR.iterdir()):
        if f.suffix.lower() not in AUDIO:
            continue
        if track.saved_notes(f) is None:
            print(f"Working out the notes of {f.name}... (takes about as long as the track)", flush=True)
        try:
            notes = track.analyze(f)
        except Exception as e:                # unreadable file: the others still work
            print(f"  could not read {f.name} ({e})")
            continue
        if notes:
            found.append((f, notes))
        else:
            print(f"  no melody found in {f.name}")
    return found


def game_songs():
    """[(file, notes)] of the game's own songs: those written in ocarina buttons alone."""
    return [(f, [(m, i * 0.5, i * 0.5 + 0.4) for i, m in enumerate(midi)])
            for _, f, midi in load_songs(SONGS_DIR / "songs.txt", need_files=False)
            if set(midi) <= set(BUTTONS.values())]


def show_tracks(found):
    if not found:
        print("No tracks yet: put .mp3 / .wav / .ogg / .flac files in songs\\, then Ctrl+Alt+T until mode 2 again")
        return
    for i, (f, notes) in enumerate(found, 1):
        print(f"  {i}. {f.stem}  ({len(notes)} notes, {notes[-1][2] - notes[0][1]:.0f} s)")
    print("Type a number here and press Enter")


def find_input(sd, name):
    """First input device with name in it, preferring WASAPI (shared, like the game).
    No name: the Windows default microphone."""
    if not name:
        for api in sd.query_hostapis():
            if api["name"] == "Windows WASAPI" and api["default_input_device"] >= 0:
                return api["default_input_device"], sd.query_devices(api["default_input_device"])
        raise SystemExit("No microphone found. Plug one in and start again")
    apis = [a["name"] for a in sd.query_hostapis()]
    found = [(i, d) for i, d in enumerate(sd.query_devices())
             if d["max_input_channels"] > 0 and name.lower() in d["name"].lower()]
    if not found:
        raise SystemExit(f"The microphone '{name}' is not connected. Plug it in, or choose another: mic.bat")
    found.sort(key=lambda x: apis[x[1]["hostapi"]] != "Windows WASAPI")
    return found[0]


def scan_new_files():
    """Add audio files in songs/ that songs.txt does not list: their melody if it is one clear
    line, else they wait to be hummed. Returns the file names still to be learned."""
    import ocarina
    listed = {f.name.lower() for _, f, _ in load_songs(need_files=False)}
    pending = []
    for f in sorted(SONGS_DIR.iterdir()):
        if f.suffix.lower() not in AUDIO or f.name.lower() in listed:
            continue
        try:
            midi, why = ocarina.extract_melody(f)
        except Exception as e:                # unreadable file: let it be hummed instead
            midi, why = None, f"could not read it ({e})"
        if midi:
            ocarina.add_song(f.name, midi, f"found in the file: {why}")
            print(f"New song {f.name}: melody found in the file ({why}), added to my_songs.txt")
        else:
            pending.append(f.name)
            print(f"{f.name}: to recognize it by humming too - Ctrl+Alt+L, sing, Ctrl+Alt+L ({why})")
    return pending


def run(mic_name):
    import queue

    import sounddevice as sd
    import soundfile as sf

    import ocarina

    pending = scan_new_files()
    playlist = analyze_tracks()
    ocarina_songs = load_songs(need_files=False)   # melodies Link plays exactly; no audio file needed
    tracks = load_songs()                           # only those with an audio file in songs\
    print("Tracks for mode 2:", ", ".join(f.stem for f, _ in playlist) or "none yet (add files to songs\\)")
    idx, dev = find_input(sd, mic_name)
    sr = int(dev["default_samplerate"])
    print(f"Mic: {dev['name']} @ {sr} Hz")
    print("Ctrl+Alt+R record / stop.  Ctrl+Alt+T switch mode.  Ctrl+Alt+S stop track.  Ctrl+C quit.")
    if pending:
        print(f"Ctrl+Alt+L: hum a new song to learn it (first: {pending[0]})")
    state = {"mode": "ocarina", "stop": False, "rec": None, "pending": pending, "list": False, "pick": None}
    print(MODES["ocarina"] + "\n")
    threading.Thread(target=hotkeys, args=(state,), daemon=True).start()
    threading.Thread(target=read_numbers, args=(state,), daemon=True).start()
    q, rec, purpose = queue.Queue(), [], None

    def on_audio(data, frames, t, status):
        if status.input_overflow:
            print("  (audio overflow - some sound was lost)")
        q.put(data.copy())

    # Callback + queue: the audio thread never waits for us, so no samples go missing.
    with sd.InputStream(device=idx, channels=1, samplerate=sr, blocksize=HOP, dtype="float32",
                        latency="high", callback=on_audio):
        while True:
            block = q.get()
            if state["stop"]:
                state["stop"] = False
                sd.stop()
                print("Track stopped")
            if state["list"]:
                state["list"] = False
                playlist = game_songs() if state["mode"] == "game" else analyze_tracks()
                show_tracks(playlist)
                while not q.empty():          # sound that piled up meanwhile is not a recording
                    q.get()
                continue
            if state["pick"]:
                pick, state["pick"] = state["pick"], None
                if state["mode"] == "ocarina":
                    print("Numbers work in modes 2 and 3: press Ctrl+Alt+T")
                elif pick.isdecimal() and 1 <= int(pick) <= len(playlist):
                    f, notes = playlist[int(pick) - 1]
                    ocarina.play_track(notes)
                    print(f"{f.stem} is ready. In the emulator press Ctrl+F6, then Ctrl+F5")
                else:
                    print("No track with this number")
                    show_tracks(playlist)
            if state["rec"]:
                purpose = state["rec"]
                rec.append(block[:, 0].astype(np.float64))
                continue
            if not rec:
                continue
            hum = np.concatenate(rec)
            rec = []
            if purpose == "learn":
                notes = ocarina.transcribe(hum, sr)
                if len(notes) < 3:
                    print("Heard too few notes - sing the melody again (Ctrl+Alt+L)")
                    continue
                name = pending.pop(0)
                ocarina.add_song(name, ocarina.in_key([n[0] for n in notes]),
                                 "learned from your humming")
                print(f"Learned {name} ({len(notes)} notes) - saved to my_songs.txt")
                ocarina_songs, tracks = load_songs(need_files=False), load_songs()
                if pending:
                    print(f"Next new song: {pending[0]} - Ctrl+Alt+L, hum it, Ctrl+Alt+L")
                continue
            sf.write(str(HERE / "last_hum.wav"), hum, sr)   # kept to check what was heard
            notes = ocarina.transcribe(hum, sr)
            if not notes:
                print("Heard no notes - sing louder or closer to the mic")
            elif state["mode"] != "track":
                song = ocarina.play(notes, ocarina_songs)
                what = f"recognized {song} - Link plays it exactly" if song else "Link plays your melody"
                print(f"Heard {len(notes)} notes, {what}. In the emulator press Ctrl+F6, then Ctrl+F5")
            else:
                hit = ocarina.match_song(notes, tracks)
                if hit:
                    file = next(f for n, f, _ in tracks if n == hit[0])
                    data, fsr = sf.read(str(file), dtype="float32")
                    sd.play(data, fsr)
                    print(f"Heard {len(notes)} notes, recognized {hit[0]} - playing its track")
                else:
                    print(f"Heard {len(notes)} notes - not like any song that has a track")


def selftest():
    """Synthesize each song (transposed, detuned, noisy, voice-like) and check it is recognized."""
    import ocarina
    sr = 48000
    songs = load_songs(need_files=False)
    ours = game_songs()
    assert len(ours) == 12 and all([n[0] for n in notes] == m for (_, notes), (_, _, m) in zip(ours, songs))
    rng = np.random.default_rng(1)
    for name, _, notes in songs:
        shift = rng.uniform(-30, -4)                  # hummed lower, in another key
        parts = [np.zeros(sr // 2)]
        for m in notes:
            m = m + shift + rng.uniform(-0.4, 0.4)    # a bit off-key
            f = 440 * 2 ** ((m - 69) / 12)
            t = np.arange(int(sr * 0.35)) / sr
            tone = sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3)) * 0.2
            parts += [tone * np.hanning(len(t)) ** 0.3, np.zeros(int(sr * 0.15))]
        audio = np.concatenate(parts + [np.zeros(sr // 2)])
        audio = audio + rng.normal(0, 0.002, len(audio))
        heard = ocarina.transcribe(audio, sr)
        hit = ocarina.match_song(heard, songs)
        assert hit and hit[0] == name, f"{name}: heard {len(heard)} notes, recognized {hit and hit[0]}"
        print(f"  ok  {name}")
    print("Self-test passed.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mic", default=SETTINGS.get("mic", ""))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--voice", action="store_true", help="record your low/middle/high note")
    a = ap.parse_args()
    if a.list:
        import sounddevice as sd
        print(sd.query_devices())
    elif a.selftest:
        selftest()
    elif a.voice:
        import ocarina
        ocarina.record_voice(a.mic)
    elif not SETTINGS.get("tas_folder"):
        print("The emulator folder is not set yet: run install.bat first")
    else:
        try:
            run(a.mic)
        except KeyboardInterrupt:
            print("Bye")
