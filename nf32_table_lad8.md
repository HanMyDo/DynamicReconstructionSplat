# Ours vs baselines at nf32 stride 8 (span 8.3 s) -- lad8

Deltas are OURS MINUS BASELINE; for LPIPS, negative favours us.
⚠️ both arms scored under OUR masks. ⚠️ MoVieS has no Dynamic Replica arm
(no correct intrinsics preset).

| sequence | baseline | n | overall | dynamic | static | SSIM | LPIPS |
|---|---|---|---|---|---|---|---|
| crowd2 | movies | 48 | +1.53 | +2.91 | -1.10 | +0.0413 | -0.0358 |
| crowd2 | neoverse | 48 | +0.25 | -2.24 | +2.61 | +0.1661 | -0.0872 |
| crowd3 | movies | 41 | +1.28 | +2.44 | -1.38 | +0.0238 | -0.0203 |
| crowd3 | neoverse | 41 | +0.07 | -2.65 | +2.77 | +0.1253 | -0.0416 |
| moving_obs | movies | 48 | +0.21 | +0.97 | -0.63 | +0.0086 | +0.0217 |
| moving_obs | neoverse | 48 | -1.63 | -2.11 | -0.96 | +0.0626 | +0.0704 |
| removing_non | movies | 48 | -0.06 | -1.22 | +1.66 | +0.0045 | -0.0125 |
| removing_non | neoverse | 48 | +2.41 | -2.99 | +6.56 | +0.1507 | -0.1051 |

⛔ Do not quote a row with n < 50: below that the LOO sample has been
shown to flip sign (the sparse 6 s row read -0.48 and became +0.70 dense).
