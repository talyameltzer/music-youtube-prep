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
- what was done (boost, compressor, applause, fade), and the compression grid as a heatmap with numbers (collapsed by default)

The page links to the videos by relative path, so keep it in the output folder. To rebuild it from the CSV files without reprocessing:

```
.venv/bin/python make_report.py ~/Desktop/for_youtube
```

### The CSV reports

`report.csv` has one row per video:
- loudness and true peak before processing, for the music alone and for the whole file
- the boost, and the true peak **after the boost, before compression**
- the compressor setting used (**threshold** and **ratio**)
- what happened at the ending
- the final numbers
- one `TP thr… r…` column for each threshold and ratio pair in the compression grid

`compression_grid.csv` has the same grid in long form, one row per video per pair. Each row shows the music's true peak and loudness with that setting, whether the peak stays within the ceiling, and which pair was used. The grid is also printed in the terminal for each video. It tries thresholds from −11 to −13 dB in 0.5 dB steps, with ratios from 1.2 to 2.0 in steps of 0.1. That's 45 pairs per video.

The grid peaks are measured before the audio is encoded to AAC. The final peaks are measured on the finished MP4, so they can differ by about ±0.3 dB.

### Heatmap of the grid

```
.venv/bin/python plot_grid.py OUTPUT/compression_grid.csv                    # one image per video
.venv/bin/python plot_grid.py OUTPUT/compression_grid.csv "performance_#9"   # one video
```

The images are saved in `OUTPUT/grid_search_TP/`, or in another folder given with `-o`. Each image shows the music's true peak for every threshold and ratio pair:
- **Colors:** blue cells stay within the ceiling and red cells go over it. Gray means close to the ceiling.
- **Dark line:** separates the pairs that stay within the ceiling from those that don't.
- **Outlined cell:** the pair the tool used.

### Moments worth a listen

For each video the tool lists times worth checking by ear. They're printed in the terminal and saved in `checkpoints.csv` (file, time, what to check):

| Check | What it finds |
|---|---|
| applause mid-video? | Loud noise-like sound between musical passages, usually applause between movements. The tool doesn't lower this applause, so decide by ear. |
| heaviest compression | The 3 moments where the compressor pulls the level down most. Listen for a squashed sound. |
| highest peak | The 3 loudest peaks left in the music. Listen for distortion. |
| sudden loud sound | A short, noise-like jump in level during the music, such as a bump, cough or dropped object. Notes have pitch, so they aren't flagged. |
| dropout | The sound cuts to complete digital silence. |
| quietest passage | The quietest 5 seconds of music after the boost, where hiss or room noise is most audible. |

Read the `!!` lines in the output. They point to things worth checking by ear, such as an ending where the fade decision was close, or peaks the tool couldn't hold under the limit.

| Option | Default | What it does |
|---|---|---|
| `--fade N` | decide from the applause | Fade the last N seconds instead. `--fade 0` means no fade. |
| `--compress auto/always/never` | `auto` | Turn the compressor on only when needed, always, or never |
| `--threshold`, `--ratio` | −11, auto | Compressor settings |
| `--ceiling` | +1.0 | True-peak limit, in dBTP |
| `--video h264` | `copy` | Re-encode the video to H.264 at 10 Mb/s, like Resolve's YouTube preset |
| `--dry-run` | | Analyze and write the reports without writing any video |

To process one video with its own settings, give it its own command. For example:
`... prep_for_youtube.py "concert/#4.mp4" --fade 6 --ratio 1.7 -o out`

**Not handled yet:** applause in the middle of a piece. If the report shows a peak "outside the music", check for it.
