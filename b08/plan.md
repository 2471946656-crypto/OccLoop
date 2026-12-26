# B08 frozen comparison

V003 camera interface, three closed lanes, one clean entry and one noisy exit preview, two small background samples for noise estimation. At most one extra RGB frame per event, exactly five per ten consecutive events. Decide and release immediately with no future data, exactly eight releases per ten. Both policies face identical quotas. Primary endpoint is released whole-group error difference (rule minus learned), paired bootstrap over independent ten-event blocks, positive lower 95% bound required for superiority. Report Brier score and action counts.

Seeds 60000–60599 train, 61000–61199 tune, 62000–62599 unseen noise range and switching, 63000–63599 reserved for iteration under local corruption. Compare learned reliability and action selection against noise-aware Gaussian color assignment with online query and release gates. No sensor noise labels at inference. Secondary results exploratory.
