# B07 protocol

Feature-level simulator after the B06 occluder, three similar parts. Both systems receive two group observations and three entrance reference crops. Exactly one exit crop per group. Rank by posterior maximum, release top 80% per test batch with deterministic ties. Report 50% and 100% too. Compare whole-group error among releases. Primary comparison is learned three-loop prior with learned crop selector vs validation-tuned B06.1 robust costs with analytic selector maximizing expected exact recovery given a perfect read. Same texture likelihood. Include matched actions and fixed lane. Claim gain only for positive lower bound on rule minus model error, paired 95% seed bootstrap reranking within each resample.

Seeds 10000–12999 for selector fitting, 20000–20999 validation, 30000–32999 primary. Freeze before primary evaluation. Reserve 40000–42999 for iteration, 50000–52999 for noisy sensor shift. No real-camera or novelty guarantee.
