# Test samples

20 clips from the dataset's **test split** (none were used in training): 10 Violence, 10 NonViolence, all with a soundtrack.
Chosen at random (`python make_test_samples.py --seed 0`), not picked to make the models look good.

- `videos/<label>/` the original clips: try them on the **Upload video** page.
- `audio/<label>/` each clip's own soundtrack as 16 kHz mono WAV: try them on the **Audio detection** page.
- `manifest.csv` true label, and each clip's mean score in the live replay (pose only and pose + audio), so you can see what to expect.

Known misses in this set: V_8 (violent, scored low by every model), NV_316 and NV_207 (non-violent, flagged when audio is used).
On the Audio Analysis page, 17 of the 20 WAVs get the right verdict.
