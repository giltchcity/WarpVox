#!/usr/bin/env python3
"""Write the Velodyne scans of a KITTI raw drive to a ROS bag (topic `velodyne_points`).

  kitti_to_bag.py RAW_DRIVE_DIR OUT.bag

RAW_DRIVE_DIR is an extracted `*_sync` drive, e.g. 2011_09_30/2011_09_30_drive_0020_sync. KITTI raw timestamps
are local German time; --utc-offset-hours (default 2, CEST) converts them to UTC, which is the time base of the
example trajectories.
"""
import argparse
import calendar
import glob
import os
from datetime import datetime

import rosbag
import rospy
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header

VELO_FIELDS = [
    PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
    PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
    PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
]


def parse_kitti_stamp(line, utc_offset_hours):
    text = line.strip()
    base, frac = text.split(".", 1) if "." in text else (text, "0")
    dt = datetime.strptime(base, "%Y-%m-%d %H:%M:%S")
    sec = calendar.timegm(dt.timetuple()) - int(utc_offset_hours * 3600)
    return rospy.Time(sec, int((frac + "000000000")[:9]))


def make_velodyne_msg(bin_path, stamp, frame_id):
    with open(bin_path, "rb") as f:
        data = f.read()
    if len(data) % 16 != 0:
        raise RuntimeError("invalid velodyne bin size: %s (%d bytes)" % (bin_path, len(data)))
    msg = PointCloud2()
    msg.header = Header(stamp=stamp, frame_id=frame_id)
    msg.height = 1
    msg.width = len(data) // 16
    msg.fields = VELO_FIELDS
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = msg.point_step * msg.width
    msg.data = data
    msg.is_dense = True
    return msg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_dir")
    ap.add_argument("out_bag")
    ap.add_argument("--topic", default="velodyne_points")
    ap.add_argument("--frame", default="velodyne")
    ap.add_argument("--utc-offset-hours", type=float, default=2.0)
    a = ap.parse_args()

    velo = os.path.join(a.raw_dir, "velodyne_points")
    bins = sorted(glob.glob(os.path.join(velo, "data", "*.bin")))
    with open(os.path.join(velo, "timestamps.txt")) as f:
        stamps = [parse_kitti_stamp(line, a.utc_offset_hours) for line in f if line.strip()]
    if not bins or len(bins) != len(stamps):
        raise SystemExit("%d scans, %d timestamps in %s" % (len(bins), len(stamps), velo))

    with rosbag.Bag(a.out_bag, "w") as bag:
        for bin_path, stamp in zip(bins, stamps):
            bag.write(a.topic, make_velodyne_msg(bin_path, stamp, a.frame), stamp)
    print("%d scans, %.9f - %.9f s -> %s" % (len(bins), stamps[0].to_sec(), stamps[-1].to_sec(), a.out_bag))


if __name__ == "__main__":
    main()
