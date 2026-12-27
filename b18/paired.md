# B18.4 paired diagnostic

Render seeds 192000–192499 twice, changing only two moving background strips from neutral to colored. No refitting. Score frozen B18.3 learned and rule gates plus hybrid on the same RGB proposals before and after common removal of clusters whose row or column span is at least 15 pixels. This is a simulator-specific size heuristic. Compare pose vs calibrated known and hybrid, and color minus neutral, paired within seed. Exploratory, not a replacement for the failed original protocol.

Regenerate after b18_model.py with the following command or use the published NPZ files.

```sh
python -c "from b18_scene import render; from b18_model import prepare; render(192000,500); render(192000,500,neutral=True); prepare(192000); prepare('192000_neutral')"
```
