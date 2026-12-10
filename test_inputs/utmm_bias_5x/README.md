# MuJoCo UT-MM with 5× initial IMU bias

These five archives contain all six scenarios for each of seeds 7, 11, 19,
23 and 29. Each sequence has 721 RGB/depth pairs at 30 Hz and 2,401 IMU
measurements at 100 Hz.

| Seed | Archive |
| --- | --- |
| 7 | [mujoco-utmm-5x-bias-seed-7.zip](mujoco-utmm-5x-bias-seed-7.zip) |
| 11 | [mujoco-utmm-5x-bias-seed-11.zip](mujoco-utmm-5x-bias-seed-11.zip) |
| 19 | [mujoco-utmm-5x-bias-seed-19.zip](mujoco-utmm-5x-bias-seed-19.zip) |
| 23 | [mujoco-utmm-5x-bias-seed-23.zip](mujoco-utmm-5x-bias-seed-23.zip) |
| 29 | [mujoco-utmm-5x-bias-seed-29.zip](mujoco-utmm-5x-bias-seed-29.zip) |

Open a ZIP's GitHub file page to download it, or fetch the five archives through
Git LFS. Verify any archive against [SHA256SUMS](SHA256SUMS).

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch mm3dgs-utmm-5x-bias https://github.com/WhiteLion1212/MuJoCoTest.git
cd MuJoCoTest
git lfs pull --include='test_inputs/utmm_bias_5x/*.zip' --exclude=''
```

## IMU settings

| Initial bias | x | y | z |
| --- | ---: | ---: | ---: |
| Accelerometer (m/s²) | +0.125 | −0.075 | +0.100 |
| Gyroscope (rad/s) | +0.0050 | −0.0030 | +0.0040 |

The simulator uses five times the baseline initial bias on every axis and
the baseline bias random walk and white noise. It regenerated the six-axis
measurements at the original timestamps. RGB, depth, camera poses, calibration
and MM3DGS configs are byte-identical to the matching baseline archives.
Each seed manifest records the bias profile and baseline version.
[Baseline dataset](https://github.com/WhiteLion1212/MuJoCoTest/tree/6928d592610cdecddd7c2456db8706be3b88746b/test_inputs/utmm)

## Use with stock MM3DGS-SLAM

Extract the higher-bias archives into a separate directory from the baseline.
Run the selected config from its extracted directory in the official MM3DGS
CUDA environment.

```sh
python /path/to/MM3DGS-SLAM/slam_top.py --config configs/seed_7_rich.yml
```

The stock UT-MM dataset loader at MM3DGS-SLAM commit
`1fae9f5d1ad50a6159717b711ae54325422202e2` loaded all 30 sequences on CPU.
The tests checked every IMU sample and compared the copied files with the
baseline. Full CUDA tracking and mapping remain unverified.
