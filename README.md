# Video prep for YouTube

Automates the DaVinci Resolve audio routine for the chamber music videos:

1. **Measure** the loudness (BS.1770, the same standard as Fairlight's meters). Also measure the true peak of the music, leaving out the closing applause.
2. **Boost** the audio to −14 LUFS. This is the "Analyze audio levels" step plus dragging the level up.
3. **Compress** if the boost would push the music's peaks over +1.0 dBTP. Threshold −11 dB, ratio 1.5, or 1.7 when the boost is more than 6.5 dB.
4. **Closing applause:**
   - Turn it down if the claps would peak over +1.0.
   - Fade it out if it's loud compared with the music. Quiet applause is left alone.
5. **Write** an MP4, a `report.html` page and CSV reports. The video picture is copied untouched, so there's no quality loss.

These rules were worked out from 15 videos processed by hand in Resolve. On those videos the tool's loudness lands within about 0.3 dB of the hand-made versions.

## Setup (once)

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
brew install ffmpeg
```

## Use

```
.venv/bin/python prep_for_youtube.py ~/Downloads/concert -o ~/Desktop/for_youtube
```

### The report page

Open `report.html` in the output folder (double-click it; Safari plays every video, including HEVC originals). It has:
- an overview table of all videos, with links to each one's section
- for each video: a player with an **Original / Processed** switch that keeps your place, so you can compare the same spot
- **Moments to check**, highlighted: click a time to play from just before it
- loudness and peaks before and after, on small scales that show the goal and the limit
- what was done (boost, compressor, applause, fade), and the compression grid as a heatmap with numbers (collapsed by default): blue cells stay within the ceiling, red ones go over, and the setting used is outlined

The page links to the videos by relative path, so keep it in the output folder. To rebuild it from the CSV files without reprocessing:

```
.venv/bin/python make_report.py ~/Desktop/for_youtube
```

### Run details

Each run also saves `run_info.json` in the output folder, so you can always tell how a set of videos was made, or make it again:
- the method (`rules`) and the exact command, including the input folder and options
- when it ran, how long it took, and which videos it processed
- every setting used (target, ceiling, compressor, fade rules, grid)
- the code version (git commit and branch, and whether there were uncommitted changes) and the Python, numpy and ffmpeg versions

The top of `report.html` shows the method, the command and the code version, with a link to the full file.

`timing.csv` records how long each step took (measuring, the compression grid, finding the limiter's windows, the export, and so on), with one row per step and video and a "total" row for each video. `x_realtime` says how many times faster than playing the video the step ran. The file is added to on every run, never rewritten, so runs can be compared; the `run` column (when it started) tells them apart, and `method` is `rules` or, with `--limiter`, `rules_limiter`.

### The CSV reports

`report.csv` has one row per video:
- loudness and true peak before processing, for the music alone and for the whole file
- the boost, and the true peak **after the boost, before compression**
- the compressor setting used (**threshold** and **ratio**)
- what happened at the ending
- the final numbers

`compression_grid.csv` has the full compression grid, one row per video per pair. Each row shows the music's true peak and loudness with that setting, whether the peak stays within the ceiling, and which pair was used. The grid is also printed in the terminal for each video. It tries thresholds from −11 to −13 dB in 0.5 dB steps, with ratios from 1.2 to 2.0 in steps of 0.1. That's 45 pairs per video.

The grid peaks are measured before the audio is encoded to AAC. The final peaks are measured on the finished MP4, so they can differ by about ±0.3 dB.

### Moments worth a listen

For each video the tool lists times worth checking by ear. They're printed in the terminal and saved in `checkpoints.csv` (file, time, what to check):

| Check | What it finds |
|---|---|
| applause mid-video? | Loud noise-like sound between musical passages, usually applause between movements. The tool doesn't lower this applause, so decide by ear. |
| heaviest compression | The 3 moments where the compressor pulls the level down most. Listen for a squashed sound. |
| highest peak | The 3 loudest peaks left in the music. Listen for distortion. |
| sudden loud sound | A short, noise-like jump in level during the music, such as a bump, cough or dropped object. Notes have pitch, so they aren't flagged. |
| dropout | The sound cuts to complete digital silence. |
| limiter | With `--limiter`: where the limiter turned a peak down by 0.5 dB or more, by how much and for how long (the 5 largest). |
| quietest passage | The quietest 5 seconds of music after the boost, where hiss or room noise is most audible. |

Read the `!!` lines in the output. They point to things worth checking by ear, such as an ending where the fade decision was close, or peaks the tool couldn't hold under the limit.

| Option | Default | What it does |
|---|---|---|
| `--fade N` | decide from the applause | Fade the last N seconds instead. `--fade 0` means no fade. |
| `--compress auto/always/never` | `auto` | Turn the compressor on only when needed, always, or never |
| `--threshold`, `--ratio` | −11, auto | Compressor settings |
| `--ceiling` | +1.0 | True-peak limit, in dBTP |
| `--limiter` | off | Add a true-peak limiter after the compressor (see below) |
| `--video h264` | `copy` | Re-encode the video to H.264 at 10 Mb/s, like Resolve's YouTube preset |
| `--dry-run` | | Analyze and write the reports without writing any video |

To process one video with its own settings, give it its own command. For example:
`... prep_for_youtube.py "concert/#4.mp4" --fade 6 --ratio 1.7 -o out`

**The limiter (`--limiter`)** is for peaks the compressor can't hold under the ceiling without turning down every loud passage, such as a few very loud moments or claps between movements. It comes last in the chain, set 0.5 dB under the ceiling (room for the peaks AAC encoding adds), and turns the sound down only for the milliseconds around such a peak. It runs at 4 times the sample rate, so it also catches peaks between samples. It is used only where it's needed: the audio is made both with and without it, and the version with it is taken only in short windows around the peaks it turns down (by 0.1 dB or more), from 0.05 s before to 0.2 s after, with a 10 ms crossfade at each end. Everywhere else the audio is exactly what it would be without the limiter, and a video it doesn't need to touch comes out identical to one made without `--limiter`. (If the source audio has a break in its timeline, the limiter is used on the whole track instead, and the report says so.) If the finished file still peaks over the ceiling, the video is made once more with the limit lowered by the excess. The report lists where it acted, under "Limiter" (with the windows used, or "not needed") and as moments to check.

**Not handled yet:** applause in the middle of a piece. If the report shows a peak "outside the music", check for it.

## Comparing methods (evaluation)

`evaluate.py` compares processing methods on a set of videos. It isn't needed to prepare a concert. Use it to decide how videos should be processed.

```
.venv/bin/python evaluate.py examples/before -o evaluation
.venv/bin/python evaluate.py examples/before -o evaluation --methods manual,rules --rerun rules
.venv/bin/python evaluate.py concert/original -o concert/evaluation --outputs concert
```

**Methods** are defined in `methods.json`. Each entry names a method class from `processing_methods/` and its options:

```json
"rules": {"class": "rules", "label": "Rules", "description": "...", "comp_ratio": 1.7}
```

| Class | What it does | Options |
|---|---|---|
| `rules` | This tool's rules (the same code as `prep_for_youtube.py`) | any setting, e.g. `"comp_ratio": 1.7` or `"target": -15` |
| `boost_only` | Yardstick: the boost to the target and nothing else | `"target"` |
| `folder` | Videos processed elsewhere, matched by file name, e.g. the manual Resolve exports | `"folder"` |
| `automaster` | [AutomasterBCCM](https://github.com/ebaenamar/AutomasterBCCM) by ebaenamar (Eduardo), run from a local clone (see below) | `"repo"`, `"editor"` or `"model"`, `"limiter"`, `"ceiling"` |
| `command` | Any external program that processes a list of videos | `"command"`, with `{python}`, `{inputs}` and `{output}` placeholders |

Every entry can also have `"label"`, `"description"` and `"yardstick": true` (shown for reference, never ranked "best"). Two entries can use the same class with different options, for example two rules variants with different ratios.

Processed videos go to `evaluation/<method>_output/`, or to `<folder>/<method>_output/` with `--outputs <folder>`, and are reused next time; add `--rerun <method>` to make them again. The last example above keeps one concert's processed versions next to its originals (e.g. `concert/rules_output/`, which `prep_for_youtube.py -o concert/rules_output` can also make), with the results in `concert/evaluation/`. Each output folder also gets `details.json` (what the method did for each video, shown on the evaluation page), `run_info.json` and `timing.csv` (how long each step took on each video).

Included are `manual` (your Resolve exports), `rules` (this tool), `boost_only` and `automaster`. `boost_only` is a yardstick: it shows what the other methods change beyond the boost. A method whose setup is missing (no folder, no clone) is skipped with a warning, unless you name it in `--methods`.

**AutoMaster** isn't part of this project: its code stays in its own repository, and runs in that repository's own Python environment (it needs Python 3.11+ and PyTorch). To set it up, next to this project's folder:

```bash
git clone https://github.com/ebaenamar/AutomasterBCCM ../ebaenamar/AutomasterBCCM
cd ../ebaenamar/AutomasterBCCM
python3.12 -m venv .venv
.venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu \
    numpy scipy soundfile pyloudnorm torch torchaudio dasp-pytorch auraloss
.venv/bin/pip install --no-deps -e .
```

It writes a WAV, which is put back into the original video (picture copied untouched, audio encoded to AAC like the other methods). Its learned settings (target loudness, EQ, compressor) are recorded in the output's `run_info.json`.

**The measures are agnostic to the processing method.** They look only at the audio a method produced, compared with the original, never at its settings or how it works. Every method, the manual version included, is judged the same way, and adding a method needs no change to the measures. The per-video "What each method did" tables come from the methods' own `details.json`; they're shown for context, and no measure uses them.

**Every method is measured against the original.** First the two are lined up in time and the overall boost is taken out, so the numbers show what the processing did beyond making the music louder. Loudness, the whole-video true peak and samples over full scale cover the whole video, as YouTube sees it; everything else covers the music only, up to the closing applause. "Best" compares each video's distance from the goal, on the videos all ranked methods share.

| Question | Measures |
|---|---|
| Ready for YouTube? | Loudness; true peak of the whole video and of the music |
| How much of the dynamics was kept? | Change in loudness range (LRA); gain riding and the deepest turn-down, from the gain-over-time curve; change in peak-to-loudness ratio |
| Any audible damage? | Distortion ratio (short-window SI-SDR, typical and worst 5%; AAC encoding alone allows about 44 dB); largest tone change per band at equal level; samples over full scale |
| How close to manual? | Only when manual exports exist: loudness and loudness-range difference, and how closely the gain curve follows the manual one |

`evaluation/evaluation.html` shows:
- a **scorecard**: the median of each measure per method, with the best one marked, and a dot per video (click a dot to open that video)
- for each video, a **player** that switches between the original and every method at the same moment
- **moments to check**, each naming the method(s) responsible: heaviest compression, least clean spot, flattened peaks, tone changes, samples over full scale, and where the methods disagree most. Clicking a method plays its version from just before the moment
- a **gain-over-time chart** for all methods; click it to play from that point

It also writes `metrics.csv` (one row per video and method), `moments.csv`, `evaluation.json` (to rebuild the page with `evaluation_page.py evaluation`), `run_info.json` and `timing.csv` (how long measuring each method's version took).

## Code layout

- `prep_for_youtube.py`: the command for preparing videos. It runs the `rules` method.
- `processing_methods/`: one file per method, each a subclass of `Method` in `base.py`.
- `evaluate.py`, with `eval_metrics.py` and `evaluation_page.py`: the evaluation.
- The other top-level files are shared helpers: measurements (`audio.py`), the report page (`make_report.py`) and run details (`run_info.py`) and step timing (`timing.py`).

**To add a method:** create a file in `processing_methods/` with a subclass of `Method` that sets `kind` and implements `process(src, dst)`, returning a dict of what it did for that video. To have its steps in `timing.csv`, wrap them in `with timing.step("name"):`. Register it in `CLASSES` in `processing_methods/__init__.py`, then add an entry to `methods.json`. If the method produces only audio, `replace_audio()` in `base.py` puts it back into the original video untouched.

