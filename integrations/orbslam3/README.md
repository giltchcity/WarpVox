# ORB-SLAM3 Integration

`loop_trajectories.patch` makes ORB-SLAM3 write the keyframe trajectory before
and after every loop closure, which is the input of WarpVox:

```text
$WARPVOX_LOOP_DIR/<start time>/loop_<k>_<timestamp>/pre/standard_trajectory_no_loop.txt
$WARPVOX_LOOP_DIR/<start time>/loop_<k>_<timestamp>/post/standard_trajectory_with_loop.txt
```

Both files hold one keyframe per line in TUM format, `t x y z qx qy qz qw`
(camera-to-world, `t` in seconds). `WARPVOX_LOOP_DIR` defaults to `./LoopData`.

## Apply

```bash
cd /path/to/ORB_SLAM3        # https://github.com/UZ-SLAMLab/ORB_SLAM3
patch -p1 < /path/to/WarpVox/integrations/orbslam3/loop_trajectories.patch
./build.sh
```

The patch only touches `src/LoopClosing.cc` and `include/LoopClosing.h`; ROS
wrappers that build these sources take it unchanged.
