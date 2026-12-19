"""First-time setup (install.bat runs it; run it again to change something):
finds the emulator's TAS folder, chooses the microphone, downloads the two neural networks.

  python configure.py --mic      only choose and test the microphone (mic.bat)
"""
import hashlib
import json
import os
import re
import shutil
import sys
import urllib.request
from pathlib import Path

from jukebox import HERE, SETTINGS, SETTINGS_FILE, find_input

MODELS = {   # file: (address, sha256)
    "nmp.onnx": (
        "https://raw.githubusercontent.com/spotify/basic-pitch/main/basic_pitch/saved_models/icassp_2022/nmp.onnx",
        "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"),
    "Kim_Vocal_2.onnx": (
        "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/Kim_Vocal_2.onnx",
        "ce74ef3b6a6024ce44211a07be9cf8bc6d87728cc852a68ab34eb8e58cde9c8b"),
}


def find_config(folder):
    """The emulator's qt-config.ini for the folder its .exe is in (or its user folder), or None."""
    folder = Path(folder)
    places = [folder / "user", folder]                          # portable: beside the .exe
    places += [Path(os.environ.get("APPDATA", "")) / exe.stem for exe in folder.glob("*.exe")]
    for place in places:
        if (place / "config" / "qt-config.ini").exists():
            return place / "config" / "qt-config.ini"
    return None


def tas_folder(config):
    """Where this emulator reads TAS scripts from."""
    m = re.search(r"^tas_directory=(.+?)\r?$", config.read_text(encoding="utf-8"), re.M)
    return Path(m[1].strip('"')) if m else config.parent.parent / "tas"


def enable_tas(text):
    """Config text with TAS switched on; None if the setting is not there."""
    new, n = re.subn(r"^tas_enable=\w+", "tas_enable=true", text, flags=re.M)
    return re.sub(r"^tas_enable\\default=\w+", r"tas_enable\\default=false", new, flags=re.M) if n else None


def choose_emulator():
    old = SETTINGS.get("tas_folder")
    print("\n1. Emulator / Эмулятор")
    if old:
        print(f"   now: {old}  (Enter = keep / оставить)")
    while True:
        answer = input("   Paste the folder where the emulator's .exe is / Вставь путь к папке с .exe эмулятора:\n   > ")
        answer = answer.strip().strip('"')
        if not answer and old:
            return old
        config = find_config(answer) if answer else None
        if config:
            break
        print("   No emulator settings there. Start the emulator once, then try again."
              "\n   Настроек эмулятора там нет. Запусти эмулятор один раз и попробуй снова.")
    folder = tas_folder(config)
    folder.mkdir(parents=True, exist_ok=True)
    with open(config, encoding="utf-8", newline="") as f:
        text = f.read()
    if not re.search(r"^tas_enable=true", text, re.M):
        new = enable_tas(text)
        if new is None:
            print("   Switch TAS on in the emulator's settings yourself. / Включи TAS в настройках эмулятора сам.")
        elif input("   TAS is off in the emulator. CLOSE the emulator, then switch it on? [y/n]\n"
                   "   TAS в эмуляторе выключен. ЗАКРОЙ эмулятор. Включить? > ").strip().lower() in ("y", "yes", "д", "да"):
            shutil.copy2(config, config.with_name(config.name + ".before-tas"))
            with open(config, "w", encoding="utf-8", newline="") as f:
                f.write(new)
            print("   Done; the old settings are kept in qt-config.ini.before-tas")
    return str(folder)


def choose_mic():
    import sounddevice as sd
    wasapi = [i for i, a in enumerate(sd.query_hostapis()) if a["name"] == "Windows WASAPI"]
    mics = [d["name"] for d in sd.query_devices() if d["max_input_channels"] > 0 and d["hostapi"] in wasapi]
    print("\n2. Microphone / Микрофон")
    for i, name in enumerate(mics, 1):
        print(f"   {i}. {name}")
    while True:
        answer = input("   Number, or Enter for the Windows default / Номер или Enter (по умолчанию в Windows): ").strip()
        if not answer:
            return ""
        if answer.isdecimal() and 1 <= int(answer) <= len(mics):
            return mics[int(answer) - 1]


def mic_verdict(loud, peak):
    if peak < 0.0005:
        return "silence: wrong microphone, or it is muted / тишина: не тот микрофон, или он выключен"
    if loud < 0.01:
        return "quiet: come closer or turn it up / тихо: подвинься ближе или прибавь громкость"
    if peak > 0.98:
        return "too loud: move back a little / слишком громко: отодвинься немного"
    return "good / хорошо"


def test_mic(name):
    import numpy as np
    import sounddevice as sd
    index, device = find_input(sd, name)
    input(f"   Press Enter and hum for 3 seconds / Нажми Enter и пой 3 секунды [{device['name']}] ")
    rate = int(device["default_samplerate"])
    sound = sd.rec(3 * rate, samplerate=rate, channels=1, device=index, dtype="float32")[:, 0]
    sd.wait()
    parts = sound[:len(sound) // 1024 * 1024].reshape(-1, 1024)
    loud = float(np.percentile(np.sqrt((parts ** 2).mean(axis=1)), 80))
    print("   " + mic_verdict(loud, float(np.abs(sound).max())))


def download_models():
    print("\n3. Neural networks for tracks (67 MB) / Нейросети для разбора треков")
    folder = HERE / "models"
    folder.mkdir(exist_ok=True)
    for name, (url, sha) in MODELS.items():
        file = folder / name
        if file.exists() and hashlib.sha256(file.read_bytes()).hexdigest() == sha:
            print(f"   {name}: ok")
            continue
        print(f"   {name}: downloading...", flush=True)
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != sha:     # changed or damaged: never run it
            raise SystemExit(f"   {name} is not the expected file, not saved. Try again later.")
        file.write_bytes(data)


def selftest():
    import tempfile
    assert [mic_verdict(*x)[:5] for x in ((0, 0), (0.003, 0.02), (0.1, 1.0), (0.1, 0.5))] == \
        ["silen", "quiet", "too l", "good "]
    with tempfile.TemporaryDirectory() as d:
        ini = Path(d) / "user" / "config" / "qt-config.ini"
        assert find_config(d) is None
        ini.parent.mkdir(parents=True)
        text = "[Controls]\r\ntas_enable\\default=true\r\ntas_enable=false\r\nother=1\r\n"
        ini.write_text(text, newline="")
        assert find_config(d) == ini and tas_folder(ini) == Path(d) / "user" / "tas"
        assert enable_tas(text) == "[Controls]\r\ntas_enable\\default=false\r\ntas_enable=true\r\nother=1\r\n"
        assert enable_tas("[Controls]\r\n") is None
        ini.write_text(text + "tas_directory=C:/my tas\r\n", newline="")
        assert tas_folder(ini) == Path("C:/my tas")
    print("Setup self-test passed")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
        raise SystemExit
    if "--mic" in sys.argv:
        mic = choose_mic()
        SETTINGS_FILE.write_text(json.dumps({**SETTINGS, "mic": mic}, indent=2, ensure_ascii=False), encoding="utf-8")
        test_mic(mic)
        raise SystemExit
    settings = {"tas_folder": choose_emulator(), "mic": choose_mic()}
    SETTINGS_FILE.write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")
    download_models()
    print("\nIs the microphone heard? mic.bat tests and changes it. / Проверить или сменить микрофон: mic.bat")
    print("Ready: voice.bat once (your voice range), then start.bat."
          "\nГотово: один раз voice.bat (диапазон голоса), потом start.bat.")
