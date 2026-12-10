# MuJoCo sequences for the stock UT-MM loader

The six scenarios in each seed archive are rich, low_texture, blackout,
motion_blur, dust and rain. Each sequence includes 721 paired RGB and
depth frames at 30 Hz and 2,401 IMU samples at 100 Hz.

| Seed | Archive |
| --- | --- |
| 7 | [mujoco-utmm-seed-7.zip](mujoco-utmm-seed-7.zip) |
| 11 | [mujoco-utmm-seed-11.zip](mujoco-utmm-seed-11.zip) |
| 19 | [mujoco-utmm-seed-19.zip](mujoco-utmm-seed-19.zip) |
| 23 | [mujoco-utmm-seed-23.zip](mujoco-utmm-seed-23.zip) |
| 29 | [mujoco-utmm-seed-29.zip](mujoco-utmm-seed-29.zip) |

Open an archive's GitHub file page and select **Download raw file**, or fetch the
five archives from this branch with Git LFS:

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch mm3dgs-utmm-five-seeds https://github.com/WhiteLion1212/MuJoCoTest.git
cd MuJoCoTest
git lfs pull --include='test_inputs/utmm/*.zip' --exclude=''
```

Extract the chosen ZIP and run this from its extracted directory in the
official MM3DGS CUDA environment:

```sh
python /path/to/MM3DGS-SLAM/slam_top.py --config configs/seed_7_rich.yml
```

Each sequence has a matching config under `configs/` with its camera
intrinsics, frame size, and depth scale. The ZIPs can be extracted together into
one directory. Each contains a README and a seed manifest.
Archive checksums are listed in [SHA256SUMS](SHA256SUMS).

The format matches the processed UT-MM loader input. RGB is stored as PNG,
depth as uint16 PNG in millimetres, and IMU as timestamped ROS-layout text
with 3-axis gyroscope and 3-axis accelerometer readings. Sequence metadata
records the original and newly generated runs.

The stock dataset loader at MM3DGS-SLAM commit
`1fae9f5d1ad50a6159717b711ae54325422202e2` was checked on all 30 sequences,
including frame counts, IMU channels and timing, poses, and calibration.
The checks ran on CPU. The full CUDA tracking and mapping run remains
unverified. Blackout and low-texture intervals preserve zero depth where the
simulator gated depth.
