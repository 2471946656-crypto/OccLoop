# B15 frozen protocol

Fresh MuJoCo paired RGB views, three same-size parts with simulated random surface variation. Entry memory must be written without exit images. Hidden reordering, quarter turns with jitter, physical partial obstruction, changed illumination. Same two views and calibrated fixed sampling lattice for all methods. Train using synthetic permutation supervision on 150000–151199, select classical rule on 152000–152239, primary 153000–153599, reserve 154000–154599 for iteration under stronger shift.

Primary all-group error reduction of learned selective memory relative to (1) development-selected classical rotation-aware matching, (2) a separately trained uniform-write model. Require positive paired 97.5% bootstrap lower bounds against both (10000 resamples by sequence). No rejection. Report entry-only ablation and individual errors. No claims about real-camera performance.
