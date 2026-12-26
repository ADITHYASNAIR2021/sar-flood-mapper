| Group | Model / run | Seeds | Valid IoU | Test IoU | Bolivia IoU | Test F1 | Test precision | Test recall | Test OA | Test κ |
|---|---|---|---|---|---|---|---|---|---|---|
| teacher | `TEACHER_S2` — Prithvi-EO-2.0-300M teacher, Sentinel-2 optical input (upper reference, needs clear sky) | 1 | – | 0.813 | 0.677 | 0.897 | 0.923 | 0.873 | 0.975 | 0.883 |
| baseline | `Otsu` — Otsu threshold per chip on VH | 1 | 0.220 | 0.232 | 0.404 | 0.376 | 0.254 | 0.729 | 0.703 | 0.237 |
| baseline | `Otsu_global` — One Otsu threshold fitted on train | 1 | 0.416 | 0.466 | 0.663 | 0.636 | 0.525 | 0.807 | 0.886 | 0.572 |
| baseline | `Otsu_s1hand` — Dataset's own S1 Otsu label | 1 | 0.507 | 0.554 | 0.718 | 0.713 | 0.682 | 0.748 | 0.926 | 0.671 |
| baseline | `UNET_R34_SUP` — U-Net ResNet-34, supervised, no KD (24.4 M) | 3 | 0.678 ± 0.008 | 0.681 ± 0.004 | 0.679 ± 0.018 | 0.810 | 0.806 | 0.814 | 0.953 | 0.783 |
| baseline | `SEGFORMER_B0` — SegFormer-B0, supervised, no KD (3.7 M) | 3 | 0.676 ± 0.007 | 0.663 ± 0.005 | 0.709 ± 0.007 | 0.797 | 0.812 | 0.784 | 0.951 | 0.770 |
| baseline | `TERRAMIND_TINY_S1` — TerraMind-tiny SAR foundation model, fine-tuned | 3 | 0.667 ± 0.011 | 0.672 ± 0.007 | 0.445 ± 0.042 | 0.804 | 0.833 | 0.777 | 0.953 | 0.778 |
| main | `NO_F3` — Student, no distillation (supervised MobileNetV3 U-Net, 6.7 M) | 3 | 0.702 ± 0.012 | 0.668 ± 0.011 | 0.656 ± 0.015 | 0.801 | 0.811 | 0.792 | 0.952 | 0.774 |
| main | `FULL` — Student + optical KD, all features F1-F5 (shipped model family) | 3 | 0.725 ± 0.001 | 0.679 ± 0.013 | 0.681 ± 0.028 | 0.808 | 0.846 | 0.775 | 0.955 | 0.783 |
| main | `FULL_R34` — Same recipe, ResNet-34 student (24.4 M) | 3 | 0.682 ± 0.011 | 0.691 ± 0.007 | 0.691 ± 0.043 | 0.817 | 0.833 | 0.802 | 0.956 | 0.792 |
| ablation | `NO_F1` — without F1 (SAR encoding VV, VH, VV-VH + dB jitter; raw VV, VH only) | 3 | 0.709 ± 0.004 | 0.680 ± 0.016 | 0.700 ± 0.046 | 0.810 | 0.839 | 0.783 | 0.955 | 0.784 |
| ablation | `NO_F2` — without F2 (ImageNet encoder initialisation; random init) | 3 | 0.657 ± 0.007 | 0.684 ± 0.001 | 0.654 ± 0.022 | 0.812 | 0.854 | 0.775 | 0.956 | 0.787 |
| ablation | `F3_UNIFORM` — F3 KD with uniform pixel weights (no confidence x cloud weighting) | 3 | 0.722 ± 0.003 | 0.684 ± 0.012 | 0.703 ± 0.009 | 0.812 | 0.831 | 0.795 | 0.955 | 0.787 |
| ablation | `NO_F4` — without F4 (Dice + Focal loss; plain BCE instead) | 3 | 0.718 ± 0.001 | 0.685 ± 0.008 | 0.692 ± 0.025 | 0.813 | 0.872 | 0.762 | 0.957 | 0.789 |
| ablation | `NO_F5` — without F5 (dropout, temperature scaling, MC-dropout) | 3 | 0.726 ± 0.003 | 0.677 ± 0.018 | 0.689 ± 0.021 | 0.807 | 0.847 | 0.771 | 0.955 | 0.782 |
| ablation | `WEAK_INDEX` — KD targets = water-index weak labels instead of the teacher | 3 | 0.703 ± 0.019 | 0.678 ± 0.003 | 0.661 ± 0.092 | 0.808 | 0.816 | 0.801 | 0.953 | 0.781 |
| ablation | `FULL_CLOUDCAL` — cloud term calibrated on train hand labels (isotonic) | 3 | 0.722 ± 0.005 | 0.686 ± 0.014 | 0.659 ± 0.054 | 0.813 | 0.857 | 0.775 | 0.956 | 0.789 |
| labels | `FULL_frac50` — FULL with 50 % of hand labels | 3 | 0.699 ± 0.012 | 0.671 ± 0.004 | 0.714 ± 0.030 | 0.803 | 0.844 | 0.766 | 0.954 | 0.777 |
| labels | `NO_F3_frac50` — no KD with 50 % of hand labels | 3 | 0.685 ± 0.006 | 0.654 ± 0.010 | 0.681 ± 0.019 | 0.791 | 0.835 | 0.751 | 0.951 | 0.763 |
| labels | `FULL_frac25` — FULL with 25 % of hand labels | 3 | 0.670 ± 0.008 | 0.669 ± 0.012 | 0.676 ± 0.024 | 0.802 | 0.813 | 0.791 | 0.952 | 0.774 |
| labels | `NO_F3_frac25` — no KD with 25 % of hand labels | 3 | 0.645 ± 0.008 | 0.669 ± 0.008 | 0.579 ± 0.063 | 0.802 | 0.800 | 0.803 | 0.951 | 0.774 |
| followup | `FULL_WEAK4K` — KD on all 3,993 weak chips | 3 | 0.720 ± 0.002 | 0.689 ± 0.001 | 0.681 ± 0.029 | 0.816 | 0.846 | 0.788 | 0.956 | 0.791 |
| followup | `FULL_W4K_TTA` — KD on 3,993 chips, teacher averaged over 4 flips | 3 | 0.718 ± 0.010 | 0.690 ± 0.009 | 0.656 ± 0.051 | 0.816 | 0.862 | 0.775 | 0.957 | 0.792 |
| followup | `FULL_W4K_TTA_frac25` — same, 25 % labels | 3 | 0.691 ± 0.004 | 0.656 ± 0.017 | 0.661 ± 0.043 | 0.792 | 0.816 | 0.770 | 0.950 | 0.764 |
| followup | `FULL_MT` — + mean-teacher consistency | 3 | 0.700 ± 0.005 | 0.690 ± 0.003 | 0.704 ± 0.013 | 0.817 | 0.832 | 0.803 | 0.956 | 0.792 |
| followup | `FULL_MT_AGREE` — + mean-teacher, KD weight = teacher/EMA agreement | 3 | 0.700 ± 0.011 | 0.686 ± 0.009 | 0.697 ± 0.023 | 0.814 | 0.823 | 0.806 | 0.955 | 0.788 |
| followup | `FULL_MT_frac25` — + mean-teacher, 25 % labels (seed 2 collapsed) | 3 | 0.499 ± 0.295 | 0.505 ± 0.290 | 0.515 ± 0.279 | 0.633 | 0.605 | 0.735 | 0.845 | 0.560 |
| followup | `FULL_2STEP` — SAR-to-SAR second distillation from a ResNet-34 ensemble | 3 | 0.708 ± 0.005 | 0.689 ± 0.001 | 0.699 ± 0.048 | 0.816 | 0.831 | 0.802 | 0.956 | 0.791 |
| followup | `FULL_CROP512` — whole 512 x 512 chips instead of 256 x 256 crops (seed 0 only) | 1 | 0.710 | 0.670 | 0.669 | 0.803 | 0.818 | 0.788 | 0.952 | 0.775 |
| followup | `NO_F3_CROP512` — no KD, whole 512 x 512 chips (seed 0 only) | 1 | 0.697 | 0.695 | 0.682 | 0.820 | 0.839 | 0.802 | 0.957 | 0.796 |
| followup | `FULL_AUX` — + JRC water occurrence, height above low ground, slope (5 input bands) | 3 | 0.722 ± 0.006 | 0.695 ± 0.005 | 0.672 ± 0.002 | 0.820 | 0.851 | 0.792 | 0.957 | 0.796 |
| followup | `FULL_NEG` — + 42 desert / wet-snow negative chips (seed 0 only, learned a shortcut) | 1 | 0.708 | 0.681 | 0.707 | 0.810 | 0.850 | 0.774 | 0.955 | 0.785 |
| followup | `FULL_NEGJRC` — + 42 negatives + 28 same-source JRC water chips | 3 | 0.712 ± 0.023 | 0.673 ± 0.018 | 0.671 ± 0.037 | 0.804 | 0.841 | 0.771 | 0.954 | 0.778 |
| budget | `NO_F3_S4` — no KD, 4x optimiser steps per epoch (D36) | 3 | 0.713 ± 0.003 | 0.681 ± 0.006 | 0.636 ± 0.041 | 0.810 | 0.840 | 0.783 | 0.955 | 0.785 |
| budget | `FULL_S4` — KD on 1,000 weak chips, 4x steps (D36) | 3 | 0.730 ± 0.003 | 0.685 ± 0.003 | 0.693 ± 0.039 | 0.813 | 0.834 | 0.794 | 0.955 | 0.788 |
| budget | `FULL_WEAK4K_S4` — KD on all 3,993 weak chips, 4x steps (D36) | 3 | 0.727 ± 0.001 | 0.701 ± 0.006 | 0.664 ± 0.015 | 0.824 | 0.868 | 0.785 | 0.959 | 0.801 |
| budget | `FULL_WEAK4K_S8` — KD on all 3,993 weak chips, 8x steps (D36) | 3 | 0.731 ± 0.001 | 0.701 ± 0.012 | 0.659 ± 0.032 | 0.824 | 0.850 | 0.800 | 0.958 | 0.800 |
