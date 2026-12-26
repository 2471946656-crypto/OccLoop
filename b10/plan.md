# B10 frozen protocol

Reuse B09 pretrained recurrent weights and V003 dual views. Development 80000–80799, primary 81000–83399, reserved stress 84000–86399. Episodes of 40 groups with drifting lane light and short visual corruption bursts. Stress combines abrupt changes, shared corruption and persistent lane order. Independent episodes, fixed clean entry and both exit crops. Release exactly eight per ten online. Tune release thresholds on development only.

Compare a gated fast and slow recurrent expert with checkpoint rollback added to a gated B09 filter bank against the same bank alone. Primary endpoint is rule minus hybrid errors among releases, paired 95% percentile bootstrap over 60 episodes. Require positive lower bound to claim improvement. Include no rollback, no gate, no slow memory and plain bank. Report corruption recall and false alarms, rollback frequency and whole-stream post-burst errors. Stress and later variants exploratory. No test labels for adaptation.
