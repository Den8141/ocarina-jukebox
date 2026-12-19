# Ocarina Jukebox

Hum into your microphone and Link plays it on the ocarina in *The Legend of Zelda: Ocarina of Time
Remake*, running in an emulator. [По-русски ниже.](#по-русски)

**Three modes** (Ctrl+Alt+T switches):

1. **Ocarina** – Link plays what you hummed. A hummed song from the game is played exactly.
2. **Tracks** – put an mp3 / wav / ogg / flac into `songs`, choose its number: Link plays its melody.
3. **Game songs** – choose one of the 12 songs of the game by number.

## What you need

- Windows 10 or 11, 64-bit
- [Python 3.11 – 3.14](https://www.python.org/downloads/windows/) – tick *Add python.exe to PATH* while installing (3.15 is too new for now)
- an emulator with TAS support and your own copy of the game, with the ocarina already obtained
- any microphone Windows sees; a graphics card is not needed
- internet for the installation only

## Install

1. Download this repository (**Code → Download ZIP**) and unpack it.
2. Start the emulator once, then close it.
3. Run `install.bat`. It asks for the emulator's folder and your microphone, offers to switch TAS on,
   and downloads two neural networks (67 MB).
4. Run `voice.bat` once: it learns how low and high you sing.

## Several microphones

The installer lists every microphone; type the number of yours, or press Enter for the Windows default.
To change it later run **`mic.bat`**: it shows the list again, then listens for 3 seconds and says whether it
hears you well. The same microphone can be used by the game and the program at once.

If another person is going to sing, run `voice.bat` again: the range is kept for one voice.

## Play

Run `start.bat` and take the ocarina out in the game.

| Keys | What |
|---|---|
| Ctrl+Alt+R | start / stop recording |
| Ctrl+Alt+T | next mode |
| number, Enter (in the program's window) | choose a track or song |
| **Ctrl+F6, then Ctrl+F5 (in the emulator)** | Link plays |
| Ctrl+Alt+L | teach it to recognize a new track by humming |
| Ctrl+Alt+S | stop the audio track |

## If something is wrong

| What happens | What to do |
|---|---|
| `Heard no notes` | `mic.bat`: is it the right microphone, and loud enough? |
| Link does not play | Ocarina out? Press Ctrl+F6 first, then Ctrl+F5, with the emulator's window in front. Is TAS on in its settings? |
| Link plays the previous tune | Ctrl+F6 was missed: it loads the new one |
| Notes are joined or skipped | Sing "ta-ta-ta" or "doo-doo-doo", not one long sound |
| The whole tune is too high or low | `voice.bat` |
| `hotkey ... is taken by another program` | Close the program that uses these keys |
| The emulator moved to another folder | `install.bat` again |

## Good to know

- Tested on one PC only, with the Fritchii emulator. It plays through the emulator's TAS scripts
  (`tas/script0-1.txt`, which it overwrites); other emulators of the yuzu family may work, untested.
- The ocarina plays one note at a time, C5 to E6. Clear voices and solo instruments work best, dense music worst.
- Working out a track takes about as long as the track. Everything runs on your PC; nothing is uploaded.

## По-русски

Напеваешь в микрофон, и Линк играет это на окарине в *Ocarina of Time Remake* на эмуляторе.

**Три режима** (переключает Ctrl+Alt+T):

1. **Окарина** – Линк играет то, что ты напел. Напетую песню из игры играет точно.
2. **Треки** – положи mp3 / wav / ogg / flac в папку `songs`, выбери номер, и Линк сыграет мелодию.
3. **Песни игры** – выбери по номеру одну из 12 песен игры.

### Что нужно

- Windows 10 или 11, 64-битная
- [Python 3.11 – 3.14](https://www.python.org/downloads/windows/), при установке поставь галочку *Add python.exe to PATH* (3.15 пока не подходит)
- эмулятор с поддержкой TAS и своя копия игры, окарина в игре уже получена
- любой микрофон, который видит Windows; видеокарта не нужна
- интернет, только на время установки

### Установка

1. Скачай репозиторий (**Code → Download ZIP**) и распакуй.
2. Один раз запусти эмулятор и закрой его.
3. Запусти `install.bat`: он спросит папку эмулятора и микрофон, предложит включить TAS и скачает две нейросети (67 МБ).
4. Один раз запусти `voice.bat`: программа узнает, как низко и высоко ты поёшь.

### Если микрофонов несколько

Установщик покажет все микрофоны: набери номер своего или нажми Enter, тогда возьмётся микрофон по умолчанию из Windows.
Сменить его потом можно через **`mic.bat`**: он снова покажет список, послушает 3 секунды и скажет, хорошо ли тебя слышно.
Игра и программа могут пользоваться одним микрофоном одновременно.

Если петь будет другой человек, запусти `voice.bat` ещё раз: диапазон хранится для одного голоса.

### Как играть

Запусти `start.bat` и достань окарину в игре.

| Клавиши | Что делают |
|---|---|
| Ctrl+Alt+R | начать / закончить запись |
| Ctrl+Alt+T | следующий режим |
| номер и Enter (в окне программы) | выбрать трек или песню |
| **Ctrl+F6, потом Ctrl+F5 (в эмуляторе)** | Линк играет |
| Ctrl+Alt+L | научить узнавать новый трек по напеву |
| Ctrl+Alt+S | остановить звук трека |

### Если что-то не так

| Что происходит | Что делать |
|---|---|
| `Heard no notes` | `mic.bat`: тот ли микрофон выбран и достаточно ли громко? |
| Линк не играет | Достань окарину, открой окно эмулятора, нажми Ctrl+F6, потом Ctrl+F5. Проверь, включён ли TAS в настройках |
| Линк играет прошлую мелодию | Не нажат Ctrl+F6: он загружает новую |
| Ноты слипаются или пропадают | Пой «та-та-та» или «ду-ду-ду», а не одним долгим звуком |
| Вся мелодия слишком высоко или низко | `voice.bat` |
| `hotkey ... is taken by another program` | Закрой программу, которая заняла эти клавиши |
| Эмулятор переехал в другую папку | Снова `install.bat` |

### Полезно знать

- Проверено только на одном компьютере с эмулятором Fritchii. Другие эмуляторы семейства yuzu могут подойти, но не проверялись.
- Программа перезаписывает файл `tas/script0-1.txt` в папке эмулятора.
- Окарина играет по одной ноте, от C5 до E6. Лучше всего выходят ясный голос и один инструмент, хуже всего плотная музыка.
- Трек разбирается примерно столько же, сколько длится. Всё работает на твоём компьютере, ничего никуда не отправляется.

## Credits

[Basic Pitch](https://github.com/spotify/basic-pitch) by Spotify (Apache-2.0) and the Kim_Vocal_2 voice
separation model from [TRvlvr/model_repo](https://github.com/TRvlvr/model_repo) are downloaded from their
own pages, not included here.

A fan project, not affiliated with or endorsed by Nintendo. No game, emulator or music is included.
