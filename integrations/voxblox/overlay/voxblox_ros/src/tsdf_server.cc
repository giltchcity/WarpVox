#include "voxblox_ros/tsdf_server.h"
#include <minkindr_conversions/kindr_msg.h>
#include <minkindr_conversions/kindr_tf.h>
#include "voxblox_ros/conversions.h"
#include "voxblox_ros/ros_params.h"
#include "voxblox/utils/distance_utils.h"
//#include "voxblox_ros/warping_voxel_grids.h"
#include <rosbag/bag.h>
#include <rosbag/view.h>
#include <boost/foreach.hpp>
#include <fstream>
#include <chrono>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <deque>
#include <iomanip>
#include <limits>
#include <sensor_msgs/image_encodings.h>
#include <sensor_msgs/CameraInfo.h>
#include <sensor_msgs/CompressedImage.h>
#include <sensor_msgs/Image.h>
#include <opencv2/imgcodecs.hpp>

#include "voxblox_ros/warpvox_bounded_support_cache.h"
#include "voxblox_ros/warpvox_persistent_kf_rgbd_cache.h"

namespace voxblox {

namespace {

#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
std::string makeBlockContributorKey(const BlockIndex& block_index) {
  std::ostringstream oss;
  oss << block_index.x() << "," << block_index.y() << "," << block_index.z();
  return oss.str();
}

std::string makeGlobalVoxelContributorKey(const GlobalIndex& voxel_index) {
  std::ostringstream oss;
  oss << voxel_index.x() << "," << voxel_index.y() << "," << voxel_index.z();
  return oss.str();
}

std::string makePixelObservationKey(int keyframe_id, int u, int v) {
  std::ostringstream oss;
  oss << keyframe_id << "," << u << "," << v;
  return oss.str();
}

bool parseBlockContributorKey(const std::string& key,
                              int* block_x, int* block_y, int* block_z) {
  CHECK_NOTNULL(block_x);
  CHECK_NOTNULL(block_y);
  CHECK_NOTNULL(block_z);
  char comma_1 = '\0';
  char comma_2 = '\0';
  std::istringstream iss(key);
  return static_cast<bool>(iss >> *block_x >> comma_1 >> *block_y >>
                           comma_2 >> *block_z) &&
         comma_1 == ',' && comma_2 == ',';
}

bool parseGlobalVoxelContributorKey(const std::string& key,
                                    long long* voxel_x,
                                    long long* voxel_y,
                                    long long* voxel_z) {
  CHECK_NOTNULL(voxel_x);
  CHECK_NOTNULL(voxel_y);
  CHECK_NOTNULL(voxel_z);
  char comma_1 = '\0';
  char comma_2 = '\0';
  std::istringstream iss(key);
  return static_cast<bool>(iss >> *voxel_x >> comma_1 >> *voxel_y >>
                           comma_2 >> *voxel_z) &&
         comma_1 == ',' && comma_2 == ',';
}

std::string sidecarPathNextTo(const std::string& base_path,
                              const std::string& sidecar_name) {
  const size_t slash_pos = base_path.find_last_of('/');
  if (slash_pos == std::string::npos) {
    return sidecar_name;
  }
  return base_path.substr(0, slash_pos + 1) + sidecar_name;
}

std::string makeConnectedVertexKey(const Point& vertex,
                                   double merge_threshold_inv) {
  std::ostringstream oss;
  oss << static_cast<long long>(
             std::llround(static_cast<double>(vertex.x()) *
                          merge_threshold_inv))
      << "," << static_cast<long long>(
                    std::llround(static_cast<double>(vertex.y()) *
                                 merge_threshold_inv))
      << "," << static_cast<long long>(
                    std::llround(static_cast<double>(vertex.z()) *
                                 merge_threshold_inv));
  return oss.str();
}

struct MeshVertexObservationRow {
  int keyframe_id;
  int u;
  int v;
  float depth_m;
  double weight_sum;
  double sdf_weighted_sum;
  double abs_sdf_weighted_sum;
  size_t update_count;
  int supporting_voxels;
  GlobalIndex edge_voxel0;
  GlobalIndex edge_voxel1;
  double edge_t;
  double edge_residual_m;
  double provenance_score;
  int endpoint_mask;
  int edge_index;

  MeshVertexObservationRow()
      : keyframe_id(-1),
        u(-1),
        v(-1),
        depth_m(0.0f),
        weight_sum(0.0),
        sdf_weighted_sum(0.0),
        abs_sdf_weighted_sum(0.0),
        update_count(0u),
        supporting_voxels(0),
        edge_t(0.5),
        edge_residual_m(std::numeric_limits<double>::infinity()),
        provenance_score(0.0),
        endpoint_mask(0),
        edge_index(-1) {
    edge_voxel0.setZero();
    edge_voxel1.setZero();
  }
};

double safeWeightedMean(double weighted_sum, double weight_sum) {
  return weight_sum > 0.0 ? weighted_sum / weight_sum
                           : std::numeric_limits<double>::infinity();
}

double clampUnit(double value) {
  return std::max(0.0, std::min(1.0, value));
}

double edgeObservationResidualMeters(double mean_sdf0, double mean_sdf1,
                                     double edge_t, double voxel_size) {
  const double denom = mean_sdf0 - mean_sdf1;
  if (std::abs(denom) < 1e-9) {
    return std::numeric_limits<double>::infinity();
  }
  const double obs_t = mean_sdf0 / denom;
  if (!std::isfinite(obs_t)) {
    return std::numeric_limits<double>::infinity();
  }
  return std::abs(clampUnit(obs_t) - edge_t) * voxel_size;
}

void trimMeshObservationCandidates(
    std::vector<MeshVertexObservationRow>* rows,
    size_t max_candidates) {
  CHECK_NOTNULL(rows);
  if (rows->size() <= max_candidates) {
    return;
  }
  std::nth_element(
      rows->begin(), rows->begin() + max_candidates, rows->end(),
      [](const MeshVertexObservationRow& a,
         const MeshVertexObservationRow& b) {
        if (a.provenance_score != b.provenance_score) {
          return a.provenance_score > b.provenance_score;
        }
        if (a.edge_residual_m != b.edge_residual_m) {
          return a.edge_residual_m < b.edge_residual_m;
        }
        if (a.weight_sum != b.weight_sum) {
          return a.weight_sum > b.weight_sum;
        }
        return a.update_count > b.update_count;
  });
  rows->resize(max_candidates);
}
#endif

}  // namespace

TsdfServer::TsdfServer(const ros::NodeHandle& nh,
                       const ros::NodeHandle& nh_private)
    : TsdfServer(nh, nh_private, getTsdfMapConfigFromRosParam(nh_private),
                 getTsdfIntegratorConfigFromRosParam(nh_private),
                 getMeshIntegratorConfigFromRosParam(nh_private)) {}

TsdfServer::TsdfServer(const ros::NodeHandle& nh,
                       const ros::NodeHandle& nh_private,
                       const TsdfMap::Config& config,
                       const TsdfIntegratorBase::Config& integrator_config,
                       const MeshIntegratorConfig& mesh_config)
    : nh_(nh),
      nh_private_(nh_private),
      verbose_(true),
      world_frame_("world"),
      icp_corrected_frame_("icp_corrected"),
      pose_corrected_frame_("pose_corrected"),
      max_block_distance_from_body_(std::numeric_limits<FloatingPoint>::max()),
      slice_level_(0.5),
      use_freespace_pointcloud_(false),
      color_map_(new RainbowColorMap()),
      publish_pointclouds_on_update_(false),
      publish_slices_(false),
      publish_pointclouds_(false),
      publish_tsdf_map_(false),
      cache_mesh_(false),
      enable_icp_(false),
      accumulate_icp_corrections_(true),
      occupancy_min_distance_voxel_size_factor_(1.0),
      pointcloud_queue_size_(1),
      num_subscribers_tsdf_map_(0),
      transformer_(nh, nh_private) {
  getServerConfigFromRosParam(nh_private);

  // Advertise topics.
  surface_pointcloud_pub_ =
      nh_private_.advertise<pcl::PointCloud<pcl::PointXYZRGB> >(
          "surface_pointcloud", 1, true);
  tsdf_pointcloud_pub_ =
      nh_private_.advertise<pcl::PointCloud<pcl::PointXYZI> >("tsdf_pointcloud",
                                                              1, true);
  occupancy_marker_pub_ =
      nh_private_.advertise<visualization_msgs::MarkerArray>("occupied_nodes",
                                                             1, true);
  tsdf_slice_pub_ = nh_private_.advertise<pcl::PointCloud<pcl::PointXYZI> >(
      "tsdf_slice", 1, true);

  nh_private_.param("pointcloud_queue_size", pointcloud_queue_size_,
                    pointcloud_queue_size_);
  pointcloud_sub_ = nh_.subscribe("pointcloud", pointcloud_queue_size_,
                                  &TsdfServer::insertPointcloud, this);

  mesh_pub_ = nh_private_.advertise<voxblox_msgs::Mesh>("mesh", 1, true);

  // Publishing/subscribing to a layer from another node (when using this as
  // a library, for example within a planner).
  tsdf_map_pub_ =
      nh_private_.advertise<voxblox_msgs::Layer>("tsdf_map_out", 1, false);
  tsdf_map_sub_ = nh_private_.subscribe("tsdf_map_in", 1,
                                        &TsdfServer::tsdfMapCallback, this);
  nh_private_.param("publish_tsdf_map", publish_tsdf_map_, publish_tsdf_map_);

  if (use_freespace_pointcloud_) {
    // points that are not inside an object, but may also not be on a surface.
    // These will only be used to mark freespace beyond the truncation distance.
    freespace_pointcloud_sub_ =
        nh_.subscribe("freespace_pointcloud", pointcloud_queue_size_,
                      &TsdfServer::insertFreespacePointcloud, this);
  }

  if (enable_icp_) {
    icp_transform_pub_ = nh_private_.advertise<geometry_msgs::TransformStamped>(
        "icp_transform", 1, true);
    nh_private_.param("icp_corrected_frame", icp_corrected_frame_,
                      icp_corrected_frame_);
    nh_private_.param("pose_corrected_frame", pose_corrected_frame_,
                      pose_corrected_frame_);
  }

  // Initialize TSDF Map and integrator.
  tsdf_map_.reset(new TsdfMap(config));

  std::string method("merged");
  nh_private_.param("method", method, method);
  if (method.compare("simple") == 0) {
    tsdf_integrator_.reset(new SimpleTsdfIntegrator(
        integrator_config, tsdf_map_->getTsdfLayerPtr()));
  } else if (method.compare("merged") == 0) {
    tsdf_integrator_.reset(new MergedTsdfIntegrator(
        integrator_config, tsdf_map_->getTsdfLayerPtr()));
  } else if (method.compare("fast") == 0) {
    tsdf_integrator_.reset(new FastTsdfIntegrator(
        integrator_config, tsdf_map_->getTsdfLayerPtr()));
  } else {
    tsdf_integrator_.reset(new SimpleTsdfIntegrator(
        integrator_config, tsdf_map_->getTsdfLayerPtr()));
  }
#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
  configureItem1VoxelUpdateCallback();
#endif

  mesh_layer_.reset(new MeshLayer(tsdf_map_->block_size()));

  mesh_integrator_.reset(new MeshIntegrator<TsdfVoxel>(
      mesh_config, tsdf_map_->getTsdfLayerPtr(), mesh_layer_.get()));

  icp_.reset(new ICP(getICPConfigFromRosParam(nh_private)));

  // Advertise services.
  generate_mesh_srv_ = nh_private_.advertiseService(
      "generate_mesh", &TsdfServer::generateMeshCallback, this);
  clear_map_srv_ = nh_private_.advertiseService(
      "clear_map", &TsdfServer::clearMapCallback, this);
  save_map_srv_ = nh_private_.advertiseService(
      "save_map", &TsdfServer::saveMapCallback, this);
  load_map_srv_ = nh_private_.advertiseService(
      "load_map", &TsdfServer::loadMapCallback, this);
  publish_pointclouds_srv_ = nh_private_.advertiseService(
      "publish_pointclouds", &TsdfServer::publishPointcloudsCallback, this);
  publish_tsdf_map_srv_ = nh_private_.advertiseService(
      "publish_map", &TsdfServer::publishTsdfMapCallback, this);
  perform_ray_casting_srv_ = nh_private_.advertiseService(
      "perform_ray_casting", &TsdfServer::performRayCastingCallback, this);

  // [Teammate's services]
  rebuild_service_ = nh_private_.advertiseService(
      "trigger_rebuild", &TsdfServer::triggerRebuildCallback, this);
  warp_mesh_service_ = nh_private_.advertiseService(
      "trigger_warping", &TsdfServer::TriggerMeshWarpCallback, this);

  // [Added] Flexible build service (Jixian)
  build_from_trajectory_service_ = nh_private_.advertiseService(
      "build_from_trajectory",
      &TsdfServer::buildFromTrajectoryCallback,
      this);
  ROS_INFO("[Jixian] Service 'build_from_trajectory' ready.");
  build_from_trajectory_depth_service_ = nh_private_.advertiseService(
      "build_from_trajectory_depth",
      &TsdfServer::buildFromTrajectoryDepthCallback,
      this);
  ROS_INFO("[Jixian] Service build_from_trajectory_depth ready.");
  build_on_map_service_ = nh_private_.advertiseService(
    "build_on_map",
    &TsdfServer::buildOnMapCallback,
    this);
  ROS_INFO("[Jixian] Service 'build_on_map' ready.");

  build_on_map_depth_video_service_ = nh_private_.advertiseService(
      "build_on_map_depth_video",
      &TsdfServer::buildOnMapDepthVideoCallback,
      this);
  ROS_INFO("[Jixian] Service 'build_on_map_depth_video' ready.");


  // If set, use a timer to progressively integrate the mesh.
  double update_mesh_every_n_sec = 1.0;
  nh_private_.param("update_mesh_every_n_sec", update_mesh_every_n_sec,
                    update_mesh_every_n_sec);

  if (update_mesh_every_n_sec > 0.0) {
    update_mesh_timer_ =
        nh_private_.createTimer(ros::Duration(update_mesh_every_n_sec),
                                &TsdfServer::updateMeshEvent, this);
  }

  double publish_map_every_n_sec = 1.0;
  nh_private_.param("publish_map_every_n_sec", publish_map_every_n_sec,
                    publish_map_every_n_sec);

  if (publish_map_every_n_sec > 0.0) {
    publish_map_timer_ =
        nh_private_.createTimer(ros::Duration(publish_map_every_n_sec),
                                &TsdfServer::publishMapEvent, this);
  }
}

void TsdfServer::getServerConfigFromRosParam(
    const ros::NodeHandle& nh_private) {
  // Before subscribing, determine minimum time between messages.
  // 0 by default.
  double min_time_between_msgs_sec = 0.0;
  nh_private.param("min_time_between_msgs_sec", min_time_between_msgs_sec,
                   min_time_between_msgs_sec);
  min_time_between_msgs_.fromSec(min_time_between_msgs_sec);

  nh_private.param("max_block_distance_from_body",
                   max_block_distance_from_body_,
                   max_block_distance_from_body_);
  nh_private.param("slice_level", slice_level_, slice_level_);
  nh_private.param("world_frame", world_frame_, world_frame_);
  nh_private.param("publish_pointclouds_on_update",
                   publish_pointclouds_on_update_,
                   publish_pointclouds_on_update_);
  nh_private.param("publish_slices", publish_slices_, publish_slices_);
  nh_private.param("publish_pointclouds", publish_pointclouds_,
                   publish_pointclouds_);

#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
  nh_private.param("provenance_max_abs_sdf_m",
                   provenance_max_abs_sdf_m_,
                   provenance_max_abs_sdf_m_);
  nh_private.param("provenance_max_obs_per_voxel",
                   provenance_max_obs_per_voxel_,
                   provenance_max_obs_per_voxel_);
  refreshItem1SidecarConfigFromRosParams();
#endif

  nh_private.param("use_freespace_pointcloud", use_freespace_pointcloud_,
                   use_freespace_pointcloud_);
  nh_private.param("pointcloud_queue_size", pointcloud_queue_size_,
                   pointcloud_queue_size_);
  nh_private.param("enable_icp", enable_icp_, enable_icp_);
  nh_private.param("accumulate_icp_corrections", accumulate_icp_corrections_,
                   accumulate_icp_corrections_);

  nh_private.param("occupancy_min_distance_voxel_size_factor",
                   occupancy_min_distance_voxel_size_factor_,
                   occupancy_min_distance_voxel_size_factor_);

  nh_private.param("verbose", verbose_, verbose_);

  // Mesh settings.
  nh_private.param("mesh_filename", mesh_filename_, mesh_filename_);
  std::string color_mode("");
  nh_private.param("color_mode", color_mode, color_mode);
  color_mode_ = getColorModeFromString(color_mode);

  // Color map for intensity pointclouds.
  std::string intensity_colormap("rainbow");
  float intensity_max_value = kDefaultMaxIntensity;
  nh_private.param("intensity_colormap", intensity_colormap,
                   intensity_colormap);
  nh_private.param("intensity_max_value", intensity_max_value,
                   intensity_max_value);

  // Default set in constructor.
  if (intensity_colormap == "rainbow") {
    color_map_.reset(new RainbowColorMap());
  } else if (intensity_colormap == "inverse_rainbow") {
    color_map_.reset(new InverseRainbowColorMap());
  } else if (intensity_colormap == "grayscale") {
    color_map_.reset(new GrayscaleColorMap());
  } else if (intensity_colormap == "inverse_grayscale") {
    color_map_.reset(new InverseGrayscaleColorMap());
  } else if (intensity_colormap == "ironbow") {
    color_map_.reset(new IronbowColorMap());
  } else {
    ROS_ERROR_STREAM("Invalid color map: " << intensity_colormap);
  }
  color_map_->setMaxValue(intensity_max_value);
}

void TsdfServer::processPointCloudMessageAndInsert(
    const sensor_msgs::PointCloud2::Ptr& pointcloud_msg,
    const Transformation& T_G_C, const bool is_freespace_pointcloud) {
  // Convert the PCL pointcloud into our awesome format.

  // Horrible hack fix to fix color parsing colors in PCL.
  bool color_pointcloud = false;
  bool has_intensity = false;
  for (size_t d = 0; d < pointcloud_msg->fields.size(); ++d) {
    if (pointcloud_msg->fields[d].name == std::string("rgb")) {
      pointcloud_msg->fields[d].datatype = sensor_msgs::PointField::FLOAT32;
      color_pointcloud = true;
    } else if (pointcloud_msg->fields[d].name == std::string("intensity")) {
      has_intensity = true;
    }
  }

  Pointcloud points_C;
  Colors colors;
  timing::Timer ptcloud_timer("ptcloud_preprocess");

  // Convert differently depending on RGB or I type.
  if (color_pointcloud) {
    pcl::PointCloud<pcl::PointXYZRGB> pointcloud_pcl;
    // pointcloud_pcl is modified below:
    pcl::fromROSMsg(*pointcloud_msg, pointcloud_pcl);
    convertPointcloud(pointcloud_pcl, color_map_, &points_C, &colors);
  } else if (has_intensity) {
    pcl::PointCloud<pcl::PointXYZI> pointcloud_pcl;
    // pointcloud_pcl is modified below:
    pcl::fromROSMsg(*pointcloud_msg, pointcloud_pcl);
    convertPointcloud(pointcloud_pcl, color_map_, &points_C, &colors);
  } else {
    pcl::PointCloud<pcl::PointXYZ> pointcloud_pcl;
    // pointcloud_pcl is modified below:
    pcl::fromROSMsg(*pointcloud_msg, pointcloud_pcl);
    convertPointcloud(pointcloud_pcl, color_map_, &points_C, &colors);
  }
  ptcloud_timer.Stop();

  Transformation T_G_C_refined = T_G_C;
  if (enable_icp_) {
    timing::Timer icp_timer("icp");
    if (!accumulate_icp_corrections_) {
      icp_corrected_transform_.setIdentity();
    }
    static Transformation T_offset;
    const size_t num_icp_updates =
        icp_->runICP(tsdf_map_->getTsdfLayer(), points_C,
                     icp_corrected_transform_ * T_G_C, &T_G_C_refined);
    if (verbose_) {
      ROS_INFO("ICP refinement performed %zu successful update steps",
               num_icp_updates);
    }
    icp_corrected_transform_ = T_G_C_refined * T_G_C.inverse();

    if (!icp_->refiningRollPitch()) {
      // its already removed internally but small floating point errors can
      // build up if accumulating transforms
      Transformation::Vector6 T_vec = icp_corrected_transform_.log();
      T_vec[3] = 0.0;
      T_vec[4] = 0.0;
      icp_corrected_transform_ = Transformation::exp(T_vec);
    }

    // Publish transforms as both TF and message.
    tf::Transform icp_tf_msg, pose_tf_msg;
    geometry_msgs::TransformStamped transform_msg;

    tf::transformKindrToTF(icp_corrected_transform_.cast<double>(),
                           &icp_tf_msg);
    tf::transformKindrToTF(T_G_C.cast<double>(), &pose_tf_msg);
    tf::transformKindrToMsg(icp_corrected_transform_.cast<double>(),
                            &transform_msg.transform);
    tf_broadcaster_.sendTransform(
        tf::StampedTransform(icp_tf_msg, pointcloud_msg->header.stamp,
                             world_frame_, icp_corrected_frame_));
    tf_broadcaster_.sendTransform(
        tf::StampedTransform(pose_tf_msg, pointcloud_msg->header.stamp,
                             icp_corrected_frame_, pose_corrected_frame_));

    transform_msg.header.frame_id = world_frame_;
    transform_msg.child_frame_id = icp_corrected_frame_;
    icp_transform_pub_.publish(transform_msg);

    icp_timer.Stop();
  }

  if (verbose_) {
    ROS_INFO("Integrating a pointcloud with %lu points.", points_C.size());
  }

  uint64_t fid = static_cast<uint64_t>(pointcloud_msg->header.stamp.toNSec());
  //tsdf_integrator_->setCurrentFrameId(fid); // sets the current frame id

  if (verbose_) {
    //ROS_INFO("Integrating a pointcloud with ID: %lu", fid);
  }

  //Rros::WallTime start = ros::WallTime::now();
  auto integrate_start = std::chrono::steady_clock::now();
  integratePointcloud(T_G_C_refined, points_C, colors, is_freespace_pointcloud);
  //Rros::WallTime end = ros::WallTime::now();
  auto integrate_end = std::chrono::steady_clock::now();
  double this_frame_sec = std::chrono::duration<double>(integrate_end - integrate_start).count();
  //accumulated_tsdf_integrate_sec_ += (end - start).toSec();
  accumulated_tsdf_integrate_sec_ += this_frame_sec;

  if (verbose_) {
    ROS_INFO("Finished integrating in %f seconds, have %lu blocks.",
             //(end - start).toSec(),
	     this_frame_sec,
             tsdf_map_->getTsdfLayer().getNumberOfAllocatedBlocks());
  }

  timing::Timer block_remove_timer("remove_distant_blocks");
  tsdf_map_->getTsdfLayerPtr()->removeDistantBlocks(
      T_G_C.getPosition(), max_block_distance_from_body_);
  mesh_layer_->clearDistantMesh(T_G_C.getPosition(),
                                max_block_distance_from_body_);
  block_remove_timer.Stop();

  // Callback for inheriting classes.
  newPoseCallback(T_G_C);
}

// Checks if we can get the next message from queue.
bool TsdfServer::getNextPointcloudFromQueue(
    std::queue<sensor_msgs::PointCloud2::Ptr>* queue,
    sensor_msgs::PointCloud2::Ptr* pointcloud_msg, Transformation* T_G_C) {
  const size_t kMaxQueueSize = 10;
  if (queue->empty()) {
    return false;
  }
  *pointcloud_msg = queue->front();
  if (transformer_.lookupTransform((*pointcloud_msg)->header.frame_id,
                                   world_frame_,
                                   (*pointcloud_msg)->header.stamp, T_G_C)) {
    queue->pop();
    return true;
  } else {
    if (queue->size() >= kMaxQueueSize) {
      ROS_ERROR_THROTTLE(60,
                         "Input pointcloud queue getting too long! Dropping "
                         "some pointclouds. Either unable to look up transform "
                         "timestamps or the processing is taking too long.");
      while (queue->size() >= kMaxQueueSize) {
        queue->pop();
      }
    }
  }
  return false;
}

void TsdfServer::insertPointcloud(
    const sensor_msgs::PointCloud2::Ptr& pointcloud_msg_in) {
  if (pointcloud_msg_in->header.stamp - last_msg_time_ptcloud_ >
      min_time_between_msgs_) {
    last_msg_time_ptcloud_ = pointcloud_msg_in->header.stamp;
    // So we have to process the queue anyway... Push this back.
    pointcloud_queue_.push(pointcloud_msg_in);
  }

  Transformation T_G_C;
  sensor_msgs::PointCloud2::Ptr pointcloud_msg;
  bool processed_any = false;
  while (
      getNextPointcloudFromQueue(&pointcloud_queue_, &pointcloud_msg, &T_G_C)) {
    constexpr bool is_freespace_pointcloud = false;
    processPointCloudMessageAndInsert(pointcloud_msg, T_G_C,
                                      is_freespace_pointcloud);
    processed_any = true;
  }

  if (!processed_any) {
    return;
  }

  if (publish_pointclouds_on_update_) {
    publishPointclouds();
  }

  if (verbose_) {
    ROS_INFO_STREAM("Timings: " << std::endl << timing::Timing::Print());
    ROS_INFO_STREAM(
        "Layer memory: " << tsdf_map_->getTsdfLayer().getMemorySize());
  }
}

void TsdfServer::insertFreespacePointcloud(
    const sensor_msgs::PointCloud2::Ptr& pointcloud_msg_in) {
  if (pointcloud_msg_in->header.stamp - last_msg_time_freespace_ptcloud_ >
      min_time_between_msgs_) {
    last_msg_time_freespace_ptcloud_ = pointcloud_msg_in->header.stamp;
    // So we have to process the queue anyway... Push this back.
    freespace_pointcloud_queue_.push(pointcloud_msg_in);
  }

  Transformation T_G_C;
  sensor_msgs::PointCloud2::Ptr pointcloud_msg;
  while (getNextPointcloudFromQueue(&freespace_pointcloud_queue_,
                                    &pointcloud_msg, &T_G_C)) {
    constexpr bool is_freespace_pointcloud = true;
    processPointCloudMessageAndInsert(pointcloud_msg, T_G_C,
                                      is_freespace_pointcloud);
  }
}

void TsdfServer::integratePointcloud(const Transformation& T_G_C,
                                     const Pointcloud& ptcloud_C,
                                     const Colors& colors,
                                     const bool is_freespace_pointcloud) {
  CHECK_EQ(ptcloud_C.size(), colors.size());
  tsdf_integrator_->integratePointCloud(T_G_C, ptcloud_C, colors,
                                        is_freespace_pointcloud);
}

#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
void TsdfServer::resetTsdfMeshUpdatedFlags() {
  BlockIndexList updated_blocks;
  tsdf_map_->getTsdfLayer().getAllUpdatedBlocks(Update::kMesh,
                                                &updated_blocks);
  for (const BlockIndex& block_index : updated_blocks) {
    Layer<TsdfVoxel>::BlockType::Ptr block_ptr =
        tsdf_map_->getTsdfLayerPtr()->getBlockPtrByIndex(block_index);
    if (block_ptr) {
      block_ptr->updated().reset(Update::kMesh);
    }
  }
}

void TsdfServer::refreshItem1SidecarConfigFromRosParams() {
  nh_private_.param("enable_item1_provenance",
                    enable_item1_provenance_,
                    enable_item1_provenance_);

  const bool default_write_item1 = enable_item1_provenance_;
  nh_private_.param("write_item1_mesh_observations",
                    write_item1_mesh_observations_,
                    default_write_item1);

  nh_private_.param("write_legacy_block_contributors",
                    write_legacy_block_contributors_,
                    write_legacy_block_contributors_);
  nh_private_.param("write_full_voxel_pixel_provenance",
                    write_full_voxel_pixel_provenance_,
                    write_full_voxel_pixel_provenance_);

  const bool default_collect_pixel =
      enable_item1_provenance_ || write_item1_mesh_observations_ ||
      write_full_voxel_pixel_provenance_;
  collect_pixel_provenance_ = default_collect_pixel;
  nh_private_.param("record_pixel_provenance",
                    collect_pixel_provenance_,
                    collect_pixel_provenance_);

  const bool default_collect_block = write_legacy_block_contributors_;
  collect_block_contributors_ = default_collect_block;
  nh_private_.param("record_block_contributors",
                    collect_block_contributors_,
                    collect_block_contributors_);
}

void TsdfServer::configureItem1VoxelUpdateCallback() {
  refreshItem1SidecarConfigFromRosParams();
  if (!collect_pixel_provenance_) {
    tsdf_integrator_->clearVoxelUpdateCallback();
    current_source_pixels_.clear();
    std::lock_guard<std::mutex> lock(voxel_pixel_contributors_mutex_);
    voxel_pixel_contributors_.clear();
    return;
  }

  tsdf_integrator_->setVoxelUpdateCallback(
      [this](const GlobalIndex& global_voxel_index,
             const TsdfIntegratorBase::SourcePointWeights& source_points,
             float update_weight, float sdf) {
        this->recordVoxelPixelUpdate(
            global_voxel_index, source_points, update_weight, sdf);
      });
}

void TsdfServer::recordUpdatedTsdfBlocksForKeyframe(int keyframe_id) {
  if (!collect_block_contributors_) {
    return;
  }
  BlockIndexList updated_blocks;
  tsdf_map_->getTsdfLayer().getAllUpdatedBlocks(Update::kMesh,
                                                &updated_blocks);
  for (const BlockIndex& block_index : updated_blocks) {
    block_contributors_[makeBlockContributorKey(block_index)].insert(
        keyframe_id);
  }
}

bool TsdfServer::writeBlockContributors(const std::string& output_path) const {
  std::ofstream ofs(output_path.c_str());
  if (!ofs.is_open()) {
    ROS_WARN("[Jixian] Failed to write block contributor sidecar: %s",
             output_path.c_str());
    return false;
  }

  ofs << "# block_x block_y block_z contributor_count keyframe_ids...\n";
  size_t rows = 0u;
  for (const auto& kv : block_contributors_) {
    int block_x = 0;
    int block_y = 0;
    int block_z = 0;
    if (!parseBlockContributorKey(kv.first, &block_x, &block_y, &block_z)) {
      continue;
    }
    ofs << block_x << '\t' << block_y << '\t' << block_z << '\t'
        << kv.second.size();
    for (int keyframe_id : kv.second) {
      ofs << '\t' << keyframe_id;
    }
    ofs << '\n';
    ++rows;
  }

  ROS_INFO("[Jixian] Wrote block contributors: %s (%zu blocks)",
           output_path.c_str(), rows);
  return true;
}

bool TsdfServer::writeVertexContributors(const std::string& output_path) const {
  Mesh combined_mesh(mesh_layer_->block_size(), Point::Zero());
  if (!convertMeshLayerToMesh(*mesh_layer_, &combined_mesh, true)) {
    ROS_WARN("[Jixian] Cannot write vertex contributors: mesh is empty.");
    return false;
  }

  std::ofstream ofs(output_path.c_str());
  if (!ofs.is_open()) {
    ROS_WARN("[Jixian] Failed to write vertex contributor sidecar: %s",
             output_path.c_str());
    return false;
  }

  ofs << "# vertex_id x y z block_x block_y block_z contributor_count "
         "keyframe_ids...\n";
  size_t rows_with_contributors = 0u;
  const Layer<TsdfVoxel>& tsdf_layer = tsdf_map_->getTsdfLayer();
  for (size_t vertex_id = 0u; vertex_id < combined_mesh.vertices.size();
       ++vertex_id) {
    const Point& vertex = combined_mesh.vertices[vertex_id];
    const BlockIndex block_index =
        tsdf_layer.computeBlockIndexFromCoordinates(vertex);
    const std::string key = makeBlockContributorKey(block_index);
    const auto contributor_it = block_contributors_.find(key);
    const size_t contributor_count =
        contributor_it == block_contributors_.end()
            ? 0u
            : contributor_it->second.size();
    if (contributor_count > 0u) {
      ++rows_with_contributors;
    }

    ofs << vertex_id << '\t' << std::setprecision(8) << vertex.x() << '\t'
        << vertex.y() << '\t' << vertex.z() << '\t' << block_index.x()
        << '\t' << block_index.y() << '\t' << block_index.z() << '\t'
        << contributor_count;
    if (contributor_it != block_contributors_.end()) {
      for (int keyframe_id : contributor_it->second) {
        ofs << '\t' << keyframe_id;
      }
    }
    ofs << '\n';
  }

  ROS_INFO("[Jixian] Wrote vertex contributors: %s (%zu/%zu vertices)",
           output_path.c_str(), rows_with_contributors,
           combined_mesh.vertices.size());
  return true;
}

void TsdfServer::recordVoxelPixelUpdate(
    const GlobalIndex& global_voxel_index,
    const TsdfIntegratorBase::SourcePointWeights& source_points,
    float update_weight, float sdf) {
  if (!collect_pixel_provenance_) {
    return;
  }
  if (current_source_pixels_.empty() || source_points.empty() ||
      update_weight <= 0.0f) {
    return;
  }
  if (provenance_max_abs_sdf_m_ >= 0.0f &&
      std::abs(sdf) > provenance_max_abs_sdf_m_) {
    return;
  }

  double source_weight_sum = 0.0;
  for (const auto& source : source_points) {
    if (source.first < current_source_pixels_.size() && source.second > 0.0f) {
      source_weight_sum += static_cast<double>(source.second);
    }
  }
  if (source_weight_sum <= 1e-12) {
    source_weight_sum = static_cast<double>(source_points.size());
  }

  const std::string voxel_key =
      makeGlobalVoxelContributorKey(global_voxel_index);

  std::lock_guard<std::mutex> lock(voxel_pixel_contributors_mutex_);
  std::map<std::string, PixelProvenanceEntry>& obs_map =
      voxel_pixel_contributors_[voxel_key];

  for (const auto& source : source_points) {
    const size_t source_idx = source.first;
    if (source_idx >= current_source_pixels_.size()) {
      continue;
    }
    const SourcePixel& pixel = current_source_pixels_[source_idx];
    if (pixel.keyframe_id < 0 || pixel.u < 0 || pixel.v < 0) {
      continue;
    }

    const double source_weight =
        source.second > 0.0f ? static_cast<double>(source.second) : 1.0;
    const double contribution_weight =
        static_cast<double>(update_weight) * source_weight / source_weight_sum;
    const std::string obs_key =
        makePixelObservationKey(pixel.keyframe_id, pixel.u, pixel.v);
    PixelProvenanceEntry& entry = obs_map[obs_key];
    if (entry.update_count == 0u) {
      entry.keyframe_id = pixel.keyframe_id;
      entry.u = pixel.u;
      entry.v = pixel.v;
      entry.depth_m = pixel.depth_m;
    }
    entry.weight_sum += contribution_weight;
    entry.sdf_weighted_sum += contribution_weight * static_cast<double>(sdf);
    entry.abs_sdf_weighted_sum +=
        contribution_weight * std::abs(static_cast<double>(sdf));
    ++entry.update_count;
  }

  while (provenance_max_obs_per_voxel_ > 0 &&
         obs_map.size() > static_cast<size_t>(provenance_max_obs_per_voxel_)) {
    auto worst_it = obs_map.end();
    double worst_weight = std::numeric_limits<double>::infinity();
    double worst_abs_sdf = -1.0;
    for (auto it = obs_map.begin(); it != obs_map.end(); ++it) {
      const PixelProvenanceEntry& candidate = it->second;
      const double candidate_abs_sdf =
          candidate.weight_sum > 0.0
              ? candidate.abs_sdf_weighted_sum / candidate.weight_sum
              : std::numeric_limits<double>::infinity();
      if (worst_it == obs_map.end() ||
          candidate.weight_sum < worst_weight ||
          (candidate.weight_sum == worst_weight &&
           candidate_abs_sdf > worst_abs_sdf)) {
        worst_it = it;
        worst_weight = candidate.weight_sum;
        worst_abs_sdf = candidate_abs_sdf;
      }
    }
    if (worst_it != obs_map.end()) {
      obs_map.erase(worst_it);
    } else {
      break;
    }
  }
}

bool TsdfServer::writeVoxelPixelContributors(
    const std::string& output_path) const {
  std::ofstream ofs(output_path.c_str());
  if (!ofs.is_open()) {
    ROS_WARN("[Jixian] Failed to write voxel pixel provenance: %s",
             output_path.c_str());
    return false;
  }

  ofs << "# voxel_x voxel_y voxel_z keyframe_id u v depth_m weight_sum "
         "sdf_mean abs_sdf_mean update_count\n";

  size_t rows = 0u;
  size_t voxels = 0u;
  std::lock_guard<std::mutex> lock(voxel_pixel_contributors_mutex_);
  for (const auto& voxel_kv : voxel_pixel_contributors_) {
    long long voxel_x = 0;
    long long voxel_y = 0;
    long long voxel_z = 0;
    if (!parseGlobalVoxelContributorKey(
            voxel_kv.first, &voxel_x, &voxel_y, &voxel_z)) {
      continue;
    }
    ++voxels;
    for (const auto& obs_kv : voxel_kv.second) {
      const PixelProvenanceEntry& entry = obs_kv.second;
      if (entry.update_count == 0u || entry.weight_sum <= 0.0) {
        continue;
      }
      const double sdf_mean = entry.sdf_weighted_sum / entry.weight_sum;
      const double abs_sdf_mean =
          entry.abs_sdf_weighted_sum / entry.weight_sum;
      ofs << voxel_x << '\t' << voxel_y << '\t' << voxel_z << '\t'
          << entry.keyframe_id << '\t' << entry.u << '\t' << entry.v << '\t'
          << std::setprecision(8) << entry.depth_m << '\t'
          << entry.weight_sum << '\t' << sdf_mean << '\t' << abs_sdf_mean
          << '\t' << entry.update_count << '\n';
      ++rows;
    }
  }

  ROS_INFO("[Jixian] Wrote voxel pixel provenance: %s (%zu voxels, %zu rows)",
           output_path.c_str(), voxels, rows);
  return true;
}

bool TsdfServer::writeVertexContributorsFromVoxelProvenance(
    const std::string& output_path) const {
  Mesh combined_mesh(mesh_layer_->block_size(), Point::Zero());
  if (!convertMeshLayerToMesh(*mesh_layer_, &combined_mesh, true)) {
    ROS_WARN("[Jixian] Cannot write voxel-derived vertex contributors: mesh is empty.");
    return false;
  }

  std::ofstream ofs(output_path.c_str());
  if (!ofs.is_open()) {
    ROS_WARN("[Jixian] Failed to write voxel-derived vertex contributors: %s",
             output_path.c_str());
    return false;
  }

  ofs << "# vertex_id x y z voxel_x voxel_y voxel_z contributor_count "
         "keyframe_ids...\n";

  const FloatingPoint voxel_size_inv =
      1.0 / tsdf_map_->getTsdfLayer().voxel_size();
  size_t rows_with_contributors = 0u;
  std::lock_guard<std::mutex> lock(voxel_pixel_contributors_mutex_);

  for (size_t vertex_id = 0u; vertex_id < combined_mesh.vertices.size();
       ++vertex_id) {
    const Point& vertex = combined_mesh.vertices[vertex_id];
    const GlobalIndex center_idx =
        getGridIndexFromPoint<GlobalIndex>(vertex, voxel_size_inv);

    std::set<int> keyframe_ids;
    for (int dz = -1; dz <= 1; ++dz) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          GlobalIndex voxel_idx = center_idx;
          voxel_idx.x() += dx;
          voxel_idx.y() += dy;
          voxel_idx.z() += dz;
          const auto voxel_it = voxel_pixel_contributors_.find(
              makeGlobalVoxelContributorKey(voxel_idx));
          if (voxel_it == voxel_pixel_contributors_.end()) {
            continue;
          }
          for (const auto& obs_kv : voxel_it->second) {
            if (obs_kv.second.update_count > 0u) {
              keyframe_ids.insert(obs_kv.second.keyframe_id);
            }
          }
        }
      }
    }

    if (!keyframe_ids.empty()) {
      ++rows_with_contributors;
    }
    ofs << vertex_id << '\t' << std::setprecision(8) << vertex.x() << '\t'
        << vertex.y() << '\t' << vertex.z() << '\t' << center_idx.x() << '\t'
        << center_idx.y() << '\t' << center_idx.z() << '\t'
        << keyframe_ids.size();
    for (int keyframe_id : keyframe_ids) {
      ofs << '\t' << keyframe_id;
    }
    ofs << '\n';
  }

  ROS_INFO("[Jixian] Wrote voxel-derived vertex contributors: %s (%zu/%zu vertices)",
           output_path.c_str(), rows_with_contributors,
           combined_mesh.vertices.size());
  return true;
}

bool TsdfServer::writeVertexPixelProvenance(
    const std::string& output_path) const {
  Mesh combined_mesh(mesh_layer_->block_size(), Point::Zero());
  if (!convertMeshLayerToMesh(*mesh_layer_, &combined_mesh, true)) {
    ROS_WARN("[Jixian] Cannot write vertex pixel provenance: mesh is empty.");
    return false;
  }

  std::ofstream ofs(output_path.c_str());
  if (!ofs.is_open()) {
    ROS_WARN("[Jixian] Failed to write vertex pixel provenance: %s",
             output_path.c_str());
    return false;
  }

  ofs << "# vertex_id x y z keyframe_id u v depth_m weight_sum sdf_mean "
         "abs_sdf_mean update_count supporting_voxels\n";

  const FloatingPoint voxel_size_inv =
      1.0 / tsdf_map_->getTsdfLayer().voxel_size();
  size_t rows = 0u;
  size_t vertices_with_obs = 0u;
  std::lock_guard<std::mutex> lock(voxel_pixel_contributors_mutex_);

  for (size_t vertex_id = 0u; vertex_id < combined_mesh.vertices.size();
       ++vertex_id) {
    const Point& vertex = combined_mesh.vertices[vertex_id];
    const GlobalIndex center_idx =
        getGridIndexFromPoint<GlobalIndex>(vertex, voxel_size_inv);

    std::map<std::string, PixelProvenanceEntry> merged_obs;
    std::map<std::string, size_t> supporting_voxels;
    for (int dz = -1; dz <= 1; ++dz) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          GlobalIndex voxel_idx = center_idx;
          voxel_idx.x() += dx;
          voxel_idx.y() += dy;
          voxel_idx.z() += dz;
          const auto voxel_it = voxel_pixel_contributors_.find(
              makeGlobalVoxelContributorKey(voxel_idx));
          if (voxel_it == voxel_pixel_contributors_.end()) {
            continue;
          }
          for (const auto& obs_kv : voxel_it->second) {
            const PixelProvenanceEntry& src = obs_kv.second;
            if (src.update_count == 0u || src.weight_sum <= 0.0) {
              continue;
            }
            PixelProvenanceEntry& dst = merged_obs[obs_kv.first];
            if (dst.update_count == 0u) {
              dst.keyframe_id = src.keyframe_id;
              dst.u = src.u;
              dst.v = src.v;
              dst.depth_m = src.depth_m;
            }
            dst.weight_sum += src.weight_sum;
            dst.sdf_weighted_sum += src.sdf_weighted_sum;
            dst.abs_sdf_weighted_sum += src.abs_sdf_weighted_sum;
            dst.update_count += src.update_count;
            ++supporting_voxels[obs_kv.first];
          }
        }
      }
    }

    if (!merged_obs.empty()) {
      ++vertices_with_obs;
    }
    for (const auto& obs_kv : merged_obs) {
      const PixelProvenanceEntry& entry = obs_kv.second;
      if (entry.weight_sum <= 0.0) {
        continue;
      }
      const double sdf_mean = entry.sdf_weighted_sum / entry.weight_sum;
      const double abs_sdf_mean =
          entry.abs_sdf_weighted_sum / entry.weight_sum;
      ofs << vertex_id << '\t' << std::setprecision(8) << vertex.x() << '\t'
          << vertex.y() << '\t' << vertex.z() << '\t'
          << entry.keyframe_id << '\t' << entry.u << '\t' << entry.v << '\t'
          << entry.depth_m << '\t' << entry.weight_sum << '\t' << sdf_mean
          << '\t' << abs_sdf_mean << '\t' << entry.update_count << '\t'
          << supporting_voxels[obs_kv.first] << '\n';
      ++rows;
    }
  }

  ROS_INFO("[Jixian] Wrote vertex pixel provenance: %s (%zu/%zu vertices, %zu rows)",
           output_path.c_str(), vertices_with_obs,
           combined_mesh.vertices.size(), rows);
  return true;
}

bool TsdfServer::writeMeshVertexObservations(
    const std::string& output_path) const {
  Mesh connected_mesh(mesh_layer_->block_size(), Point::Zero());
  if (!convertMeshLayerToMesh(*mesh_layer_, &connected_mesh, true)) {
    ROS_WARN("[Jixian] Cannot write mesh vertex observations: mesh is empty.");
    return false;
  }

  constexpr double kConnectedVertexMergeThreshold = 1e-10;
  constexpr size_t kMaxRowsPerVertex = 64u;
  constexpr size_t kMaxCandidatesPerVertex = 512u;
  const double merge_threshold_inv = 1.0 / kConnectedVertexMergeThreshold;
  const double voxel_size =
      static_cast<double>(tsdf_map_->getTsdfLayer().voxel_size());
  const double edge_residual_sigma = std::max(1e-6, 0.5 * voxel_size);

  std::map<std::string, size_t> connected_vertex_ids;
  for (size_t vertex_id = 0u; vertex_id < connected_mesh.vertices.size();
       ++vertex_id) {
    connected_vertex_ids[makeConnectedVertexKey(
        connected_mesh.vertices[vertex_id], merge_threshold_inv)] = vertex_id;
  }

  std::vector<std::vector<MeshVertexObservationRow> > rows_by_vertex(
      connected_mesh.vertices.size());
  std::vector<std::set<int> > keyframes_by_vertex(
      connected_mesh.vertices.size());

  const std::string endpoint_output_path = sidecarPathNextTo(
      output_path, "voxblox_mesh_vertex_endpoint_updates.tsv");
  std::ofstream endpoint_ofs(endpoint_output_path.c_str());
  if (!endpoint_ofs.is_open()) {
    ROS_WARN("[Jixian] Failed to write exact mesh vertex endpoint updates: %s",
             endpoint_output_path.c_str());
    return false;
  }
  endpoint_ofs
      << "# vertex_id x y z raw_x raw_y raw_z edge_index edge_t "
         "endpoint_id voxel_x voxel_y voxel_z endpoint_sdf endpoint_weight "
         "keyframe_id u v depth_m weight_sum sdf_mean abs_sdf_mean update_count\n";
  endpoint_ofs
      << "# source=exact_mc_edge_endpoint_voxel_pixel_updates "
         "meaning=mesh_vertex_inherits_the_integrated_pixel_updates_of_the_two_"
         "tsdf_voxels_used_by_marching_cubes\n";

  size_t raw_vertices_with_edge = 0u;
  size_t raw_vertices_matched_to_connected = 0u;
  size_t raw_edges_with_observations = 0u;
  size_t exact_endpoint_rows_written = 0u;
  std::set<std::string> exact_endpoint_rows_seen;

  BlockIndexList mesh_indices;
  mesh_layer_->getAllAllocatedMeshes(&mesh_indices);

  std::lock_guard<std::mutex> lock(voxel_pixel_contributors_mutex_);
  for (const BlockIndex& block_index : mesh_indices) {
    Mesh::ConstPtr mesh = mesh_layer_->getMeshPtrByIndex(block_index);
    if (!mesh || mesh->vertices.empty() || !mesh->hasVertexProvenance()) {
      continue;
    }

    for (size_t raw_vertex_id = 0u; raw_vertex_id < mesh->vertices.size();
         ++raw_vertex_id) {
      const Mesh::MeshVertexProvenance& provenance =
          mesh->vertex_provenance[raw_vertex_id];
      if (!provenance.valid) {
        continue;
      }
      ++raw_vertices_with_edge;

      const auto connected_it = connected_vertex_ids.find(
          makeConnectedVertexKey(mesh->vertices[raw_vertex_id],
                                 merge_threshold_inv));
      if (connected_it == connected_vertex_ids.end()) {
        continue;
      }
      ++raw_vertices_matched_to_connected;
      const size_t connected_vertex_id = connected_it->second;

      std::map<std::string, PixelProvenanceEntry> endpoint_observations[2];
      const GlobalIndex endpoint_voxels[2] = {
          provenance.voxel0, provenance.voxel1};
      const double edge_t = clampUnit(
          static_cast<double>(provenance.interpolation_t));
      const double endpoint_sdf[2] = {
          static_cast<double>(provenance.sdf0),
          static_cast<double>(provenance.sdf1)};
      const double endpoint_weights[2] = {1.0 - edge_t, edge_t};
      for (int endpoint_id = 0; endpoint_id < 2; ++endpoint_id) {
        const GlobalIndex& endpoint_voxel = endpoint_voxels[endpoint_id];
        const auto voxel_it = voxel_pixel_contributors_.find(
            makeGlobalVoxelContributorKey(endpoint_voxel));
        if (voxel_it == voxel_pixel_contributors_.end()) {
          continue;
        }
        for (const auto& obs_kv : voxel_it->second) {
          const PixelProvenanceEntry& src = obs_kv.second;
          if (src.update_count == 0u || src.weight_sum <= 0.0) {
            continue;
          }
          std::ostringstream exact_key;
          exact_key << connected_vertex_id << "|" << endpoint_id << "|"
                    << endpoint_voxel.x() << "," << endpoint_voxel.y() << ","
                    << endpoint_voxel.z() << "|" << obs_kv.first;
          if (exact_endpoint_rows_seen.insert(exact_key.str()).second) {
            const double sdf_mean =
                safeWeightedMean(src.sdf_weighted_sum, src.weight_sum);
            const double abs_sdf_mean =
                safeWeightedMean(src.abs_sdf_weighted_sum, src.weight_sum);
            const Point& connected_vertex =
                connected_mesh.vertices[connected_vertex_id];
            const Point& raw_vertex = mesh->vertices[raw_vertex_id];
            endpoint_ofs << connected_vertex_id << '\t' << std::setprecision(8)
                         << connected_vertex.x() << '\t' << connected_vertex.y()
                         << '\t' << connected_vertex.z() << '\t'
                         << raw_vertex.x() << '\t' << raw_vertex.y() << '\t'
                         << raw_vertex.z() << '\t' << provenance.edge_index
                         << '\t' << edge_t << '\t' << endpoint_id << '\t'
                         << endpoint_voxel.x() << '\t' << endpoint_voxel.y()
                         << '\t' << endpoint_voxel.z() << '\t'
                         << endpoint_sdf[endpoint_id] << '\t'
                         << endpoint_weights[endpoint_id] << '\t'
                         << src.keyframe_id << '\t' << src.u << '\t'
                         << src.v << '\t' << src.depth_m << '\t'
                         << src.weight_sum << '\t' << sdf_mean << '\t'
                         << abs_sdf_mean << '\t' << src.update_count << '\n';
            ++exact_endpoint_rows_written;
          }
          PixelProvenanceEntry& dst =
              endpoint_observations[endpoint_id][obs_kv.first];
          if (dst.update_count == 0u) {
            dst.keyframe_id = src.keyframe_id;
            dst.u = src.u;
            dst.v = src.v;
            dst.depth_m = src.depth_m;
          }
          dst.weight_sum += src.weight_sum;
          dst.sdf_weighted_sum += src.sdf_weighted_sum;
          dst.abs_sdf_weighted_sum += src.abs_sdf_weighted_sum;
          dst.update_count += src.update_count;
        }
      }

      std::set<std::string> observation_keys;
      for (const auto& obs_kv : endpoint_observations[0]) {
        observation_keys.insert(obs_kv.first);
      }
      for (const auto& obs_kv : endpoint_observations[1]) {
        observation_keys.insert(obs_kv.first);
      }

      if (observation_keys.empty()) {
        continue;
      }
      ++raw_edges_with_observations;
      std::vector<MeshVertexObservationRow>& vertex_rows =
          rows_by_vertex[connected_vertex_id];
      const double interpolation_weights[2] = {1.0 - edge_t, edge_t};
      for (const std::string& obs_key : observation_keys) {
        const PixelProvenanceEntry* endpoint_entries[2] = {nullptr, nullptr};
        const auto e0_it = endpoint_observations[0].find(obs_key);
        const auto e1_it = endpoint_observations[1].find(obs_key);
        if (e0_it != endpoint_observations[0].end()) {
          endpoint_entries[0] = &e0_it->second;
        }
        if (e1_it != endpoint_observations[1].end()) {
          endpoint_entries[1] = &e1_it->second;
        }

        MeshVertexObservationRow row;
        row.edge_voxel0 = provenance.voxel0;
        row.edge_voxel1 = provenance.voxel1;
        row.edge_index = provenance.edge_index;
        row.edge_t = edge_t;

        double raw_weight_sum = 0.0;
        double score_weight_sum = 0.0;
        double mean_sdf[2] = {
            std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity()};
        for (int endpoint_id = 0; endpoint_id < 2; ++endpoint_id) {
          const PixelProvenanceEntry* entry = endpoint_entries[endpoint_id];
          if (!entry || entry->weight_sum <= 0.0 || entry->update_count == 0u) {
            continue;
          }
          if (entry->keyframe_id >= 0) {
            keyframes_by_vertex[connected_vertex_id].insert(entry->keyframe_id);
          }
          if (row.update_count == 0u) {
            row.keyframe_id = entry->keyframe_id;
            row.u = entry->u;
            row.v = entry->v;
            row.depth_m = entry->depth_m;
          }

          const double endpoint_weight =
              std::max(1e-4, interpolation_weights[endpoint_id]);
          raw_weight_sum += entry->weight_sum;
          score_weight_sum += entry->weight_sum * endpoint_weight;
          mean_sdf[endpoint_id] =
              safeWeightedMean(entry->sdf_weighted_sum, entry->weight_sum);
          row.update_count += entry->update_count;
          row.endpoint_mask |= (1 << endpoint_id);
          ++row.supporting_voxels;
        }

        if (raw_weight_sum <= 0.0 || row.supporting_voxels == 0) {
          continue;
        }

        if (row.supporting_voxels == 2) {
          row.edge_residual_m = edgeObservationResidualMeters(
              mean_sdf[0], mean_sdf[1], edge_t, voxel_size);
          const bool brackets_surface = mean_sdf[0] * mean_sdf[1] <= 0.0;
          const double residual_score = std::isfinite(row.edge_residual_m)
              ? std::exp(-row.edge_residual_m / edge_residual_sigma)
              : 0.0;
          row.provenance_score =
              score_weight_sum * residual_score *
              (brackets_surface ? 2.0 : 0.25);
        } else {
          const int endpoint_id = endpoint_entries[0] ? 0 : 1;
          const double endpoint_distance_to_vertex =
              (endpoint_id == 0 ? edge_t : (1.0 - edge_t)) * voxel_size;
          const double endpoint_mean_sdf = mean_sdf[endpoint_id];
          const double sdf_consistency =
              std::isfinite(endpoint_mean_sdf)
                  ? std::abs(endpoint_mean_sdf - endpoint_sdf[endpoint_id])
                  : voxel_size;
          row.edge_residual_m =
              endpoint_distance_to_vertex + std::min(voxel_size,
                                                     sdf_consistency);
          row.provenance_score =
              score_weight_sum *
              std::exp(-row.edge_residual_m / edge_residual_sigma) * 0.25;
        }

        if (row.provenance_score <= 0.0 || !std::isfinite(row.edge_residual_m)) {
          continue;
        }

        row.weight_sum = row.provenance_score;
        row.sdf_weighted_sum = 0.0;
        row.abs_sdf_weighted_sum = row.weight_sum * row.edge_residual_m;
        vertex_rows.push_back(row);
      }
      if (vertex_rows.size() > kMaxCandidatesPerVertex * 2u) {
        trimMeshObservationCandidates(&vertex_rows, kMaxCandidatesPerVertex);
      }
    }
  }

  std::ofstream ofs(output_path.c_str());
  if (!ofs.is_open()) {
    ROS_WARN("[Jixian] Failed to write mesh vertex observations: %s",
             output_path.c_str());
    return false;
  }

  ofs << "# vertex_id x y z keyframe_id u v depth_m weight_sum sdf_mean "
         "abs_sdf_mean update_count supporting_voxels rank "
         "edge0_x edge0_y edge0_z edge1_x edge1_y edge1_z edge_index "
         "edge_t endpoint_mask edge_residual_m provenance_score\n";
  ofs << "# source=mc_edge_zero_crossing_weighted_pixel_provenance "
         "top_k_per_vertex=" << kMaxRowsPerVertex
      << " connected_vertex_merge_threshold="
      << kConnectedVertexMergeThreshold << "\n";

  size_t vertices_with_observations = 0u;
  size_t rows_written = 0u;
  for (size_t vertex_id = 0u; vertex_id < connected_mesh.vertices.size();
       ++vertex_id) {
    std::vector<MeshVertexObservationRow>& rows = rows_by_vertex[vertex_id];
    if (rows.empty()) {
      continue;
    }
    trimMeshObservationCandidates(&rows, kMaxRowsPerVertex);
    std::sort(rows.begin(), rows.end(),
              [](const MeshVertexObservationRow& a,
                 const MeshVertexObservationRow& b) {
                if (a.provenance_score != b.provenance_score) {
                  return a.provenance_score > b.provenance_score;
                }
                if (a.edge_residual_m != b.edge_residual_m) {
                  return a.edge_residual_m < b.edge_residual_m;
                }
                if (a.weight_sum != b.weight_sum) {
                  return a.weight_sum > b.weight_sum;
                }
                return a.update_count > b.update_count;
              });

    ++vertices_with_observations;
    const Point& vertex = connected_mesh.vertices[vertex_id];
    for (size_t rank = 0u; rank < rows.size(); ++rank) {
      const MeshVertexObservationRow& row = rows[rank];
      if (row.weight_sum <= 0.0) {
        continue;
      }
      const double sdf_mean = row.sdf_weighted_sum / row.weight_sum;
      const double abs_sdf_mean = row.abs_sdf_weighted_sum / row.weight_sum;
      ofs << vertex_id << '\t' << std::setprecision(8)
          << vertex.x() << '\t' << vertex.y() << '\t' << vertex.z() << '\t'
          << row.keyframe_id << '\t' << row.u << '\t' << row.v << '\t'
          << row.depth_m << '\t' << row.weight_sum << '\t' << sdf_mean
          << '\t' << abs_sdf_mean << '\t' << row.update_count << '\t'
          << row.supporting_voxels << '\t' << rank << '\t'
          << row.edge_voxel0.x() << '\t' << row.edge_voxel0.y() << '\t'
          << row.edge_voxel0.z() << '\t' << row.edge_voxel1.x() << '\t'
          << row.edge_voxel1.y() << '\t' << row.edge_voxel1.z() << '\t'
          << row.edge_index << '\t' << row.edge_t << '\t'
          << row.endpoint_mask << '\t' << row.edge_residual_m << '\t'
          << row.provenance_score << '\n';
      ++rows_written;
    }
  }

	  ROS_INFO("[Jixian] Wrote mesh vertex observations: %s "
	           "(%zu/%zu connected vertices, %zu rows, %zu raw edge vertices, "
	           "%zu raw edge vertices matched, %zu raw edges with observations)",
	           output_path.c_str(), vertices_with_observations,
	           connected_mesh.vertices.size(), rows_written,
		   raw_vertices_with_edge, raw_vertices_matched_to_connected,
		   raw_edges_with_observations);
  ROS_INFO("[Jixian] Wrote exact mesh vertex endpoint updates: %s "
           "(%zu rows)",
           endpoint_output_path.c_str(), exact_endpoint_rows_written);

  const std::string kf_output_path =
      sidecarPathNextTo(output_path, "voxblox_vertex_kf_observations.tsv");
  std::ofstream kf_ofs(kf_output_path.c_str());
  if (!kf_ofs.is_open()) {
    ROS_WARN("[Jixian] Failed to write mesh vertex KF observations: %s",
             kf_output_path.c_str());
    return true;
  }

  kf_ofs << "# vertex_id x y z block_x block_y block_z contributor_count "
            "keyframe_ids...\n";
  kf_ofs << "# source=mc_edge_endpoint_voxel_all_kf_provenance "
            "paired_with=voxblox_mesh_vertex_observations.tsv\n";
  size_t vertices_with_kfs = 0u;
  size_t total_kfs = 0u;
  for (size_t vertex_id = 0u; vertex_id < connected_mesh.vertices.size();
       ++vertex_id) {
    const Point& vertex = connected_mesh.vertices[vertex_id];
    const std::set<int>& kfs = keyframes_by_vertex[vertex_id];
    if (!kfs.empty()) {
      ++vertices_with_kfs;
      total_kfs += kfs.size();
    }
    kf_ofs << vertex_id << '\t' << std::setprecision(8)
           << vertex.x() << '\t' << vertex.y() << '\t' << vertex.z()
           << "\t0\t0\t0\t" << kfs.size();
    for (int keyframe_id : kfs) {
      kf_ofs << '\t' << keyframe_id;
    }
    kf_ofs << '\n';
  }
  ROS_INFO("[Jixian] Wrote mesh vertex KF observations: %s "
           "(%zu/%zu vertices, %zu total KFs, avg %.2f)",
           kf_output_path.c_str(), vertices_with_kfs,
           connected_mesh.vertices.size(), total_kfs,
           vertices_with_kfs > 0u
               ? static_cast<double>(total_kfs) /
                     static_cast<double>(vertices_with_kfs)
               : 0.0);
  return true;
}
#endif

void TsdfServer::publishAllUpdatedTsdfVoxels() {
  // Create a pointcloud with distance = intensity.
  pcl::PointCloud<pcl::PointXYZI> pointcloud;

  createDistancePointcloudFromTsdfLayer(tsdf_map_->getTsdfLayer(), &pointcloud);

  pointcloud.header.frame_id = world_frame_;
  tsdf_pointcloud_pub_.publish(pointcloud);
}

void TsdfServer::publishTsdfSurfacePoints() {
  // Create a pointcloud with distance = intensity.
  pcl::PointCloud<pcl::PointXYZRGB> pointcloud;
  const float surface_distance_thresh =
      tsdf_map_->getTsdfLayer().voxel_size() * 0.75;
  createSurfacePointcloudFromTsdfLayer(tsdf_map_->getTsdfLayer(),
                                       surface_distance_thresh, &pointcloud);

  pointcloud.header.frame_id = world_frame_;
  surface_pointcloud_pub_.publish(pointcloud);
}

void TsdfServer::publishTsdfOccupiedNodes() {
  // Create a pointcloud with distance = intensity.
  visualization_msgs::MarkerArray marker_array;
  createOccupancyBlocksFromTsdfLayer(
      tsdf_map_->getTsdfLayer(), world_frame_,
      tsdf_map_->getTsdfLayer().voxel_size() *
          occupancy_min_distance_voxel_size_factor_,
      &marker_array);
  occupancy_marker_pub_.publish(marker_array);
}

void TsdfServer::publishSlices() {
  pcl::PointCloud<pcl::PointXYZI> pointcloud;

  createDistancePointcloudFromTsdfLayerSlice(tsdf_map_->getTsdfLayer(), 2,
                                             slice_level_, &pointcloud);

  pointcloud.header.frame_id = world_frame_;
  tsdf_slice_pub_.publish(pointcloud);
}

void TsdfServer::publishMap(bool reset_remote_map) {
  if (!publish_tsdf_map_) {
    return;
  }
  int subscribers = this->tsdf_map_pub_.getNumSubscribers();
  if (subscribers > 0) {
    if (num_subscribers_tsdf_map_ < subscribers) {
      // Always reset the remote map and send all when a new subscriber
      // subscribes. A bit of overhead for other subscribers, but better than
      // inconsistent map states.
      reset_remote_map = true;
    }
    const bool only_updated = !reset_remote_map;
    timing::Timer publish_map_timer("map/publish_tsdf");
    voxblox_msgs::Layer layer_msg;
    serializeLayerAsMsg<TsdfVoxel>(this->tsdf_map_->getTsdfLayer(),
                                   only_updated, &layer_msg);
    if (reset_remote_map) {
      layer_msg.action = static_cast<uint8_t>(MapDerializationAction::kReset);
    }
    this->tsdf_map_pub_.publish(layer_msg);
    publish_map_timer.Stop();
  }
  num_subscribers_tsdf_map_ = subscribers;
}

void TsdfServer::publishPointclouds() {
  // Combined function to publish all possible pointcloud messages -- surface
  // pointclouds, updated points, and occupied points.
  publishAllUpdatedTsdfVoxels();
  publishTsdfSurfacePoints();
  publishTsdfOccupiedNodes();
  if (publish_slices_) {
    publishSlices();
  }
}

void TsdfServer::updateMesh() {
  if (verbose_) {
    ROS_INFO("Updating mesh.");
  }

  timing::Timer generate_mesh_timer("mesh/update");
  constexpr bool only_mesh_updated_blocks = true;
  constexpr bool clear_updated_flag = true;
  mesh_integrator_->generateMesh(only_mesh_updated_blocks, clear_updated_flag);
  generate_mesh_timer.Stop();

  timing::Timer publish_mesh_timer("mesh/publish");

  voxblox_msgs::Mesh mesh_msg;
  generateVoxbloxMeshMsg(mesh_layer_, color_mode_, &mesh_msg);
  mesh_msg.header.frame_id = world_frame_;
  mesh_pub_.publish(mesh_msg);

  if (cache_mesh_) {
    cached_mesh_msg_ = mesh_msg;
  }

  publish_mesh_timer.Stop();

  if (publish_pointclouds_ && !publish_pointclouds_on_update_) {
    publishPointclouds();
  }
}

bool TsdfServer::generateMesh() {
#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
  refreshItem1SidecarConfigFromRosParams();
#endif
  timing::Timer generate_mesh_timer("mesh/generate");
  const bool clear_mesh = true;
  if (clear_mesh) {
    constexpr bool only_mesh_updated_blocks = false;
    constexpr bool clear_updated_flag = true;
    mesh_integrator_->generateMesh(only_mesh_updated_blocks,
                                   clear_updated_flag);
  } else {
    constexpr bool only_mesh_updated_blocks = true;
    constexpr bool clear_updated_flag = true;
    mesh_integrator_->generateMesh(only_mesh_updated_blocks,
                                   clear_updated_flag);
  }
  generate_mesh_timer.Stop();

  timing::Timer publish_mesh_timer("mesh/publish");
  voxblox_msgs::Mesh mesh_msg;
  generateVoxbloxMeshMsg(mesh_layer_, color_mode_, &mesh_msg);
  mesh_msg.header.frame_id = world_frame_;
  mesh_pub_.publish(mesh_msg);

  publish_mesh_timer.Stop();

  if (!mesh_filename_.empty()) {
    timing::Timer output_mesh_timer("mesh/output");
    const bool success = outputMeshLayerAsPly(mesh_filename_, *mesh_layer_);
    output_mesh_timer.Stop();
    if (success) {
      ROS_INFO("Output file as PLY: %s", mesh_filename_.c_str());
#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
      if (write_item1_mesh_observations_) {
        writeMeshVertexObservations(
            sidecarPathNextTo(mesh_filename_,
                              "voxblox_mesh_vertex_observations.tsv"));
      }
#endif
    } else {
      ROS_INFO("Failed to output mesh as PLY: %s", mesh_filename_.c_str());
    }
  }

  ROS_INFO_STREAM("Mesh Timings: " << std::endl << timing::Timing::Print());
  return true;
}

bool TsdfServer::saveMap(const std::string& file_path) {
#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
  refreshItem1SidecarConfigFromRosParams();
#endif
  // Inheriting classes should add saving other layers to this function.
  ROS_INFO("saving tsdf map to %s", file_path.c_str());
  const bool success = io::SaveLayer(tsdf_map_->getTsdfLayer(), file_path);
#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
  if (success) {
    if (write_legacy_block_contributors_) {
      writeBlockContributors(
          sidecarPathNextTo(file_path, "voxblox_block_contributors.tsv"));
    }
    if (write_full_voxel_pixel_provenance_) {
      writeVoxelPixelContributors(
          sidecarPathNextTo(file_path, "voxblox_voxel_pixel_provenance.tsv"));
    }
  }
#endif
  return success;
}

bool TsdfServer::loadMap(const std::string& file_path) {
  // Inheriting classes should add other layers to load, as this will only
  // load
  // the TSDF layer.
  constexpr bool kMulitpleLayerSupport = true;
  bool success = io::LoadBlocksFromFile(
      file_path, Layer<TsdfVoxel>::BlockMergingStrategy::kReplace,
      kMulitpleLayerSupport, tsdf_map_->getTsdfLayerPtr());
  if (success) {
    LOG(INFO) << "Successfully loaded TSDF layer.";
  }
  return success;
}

bool TsdfServer::clearMapCallback(std_srvs::Empty::Request& /*request*/,
                                  std_srvs::Empty::Response&
                                  /*response*/) {  // NOLINT
  clear();
  return true;
}

bool TsdfServer::generateMeshCallback(std_srvs::Empty::Request& /*request*/,
                                      std_srvs::Empty::Response&
                                      /*response*/) {  // NOLINT
  return generateMesh();
}

bool TsdfServer::saveMapCallback(voxblox_msgs::FilePath::Request& request,
                                 voxblox_msgs::FilePath::Response&
                                 /*response*/) {  // NOLINT
  return saveMap(request.file_path);
}

bool TsdfServer::loadMapCallback(voxblox_msgs::FilePath::Request& request,
                                 voxblox_msgs::FilePath::Response&
                                 /*response*/) {  // NOLINT
  bool success = loadMap(request.file_path);
  return success;
}

bool TsdfServer::publishPointcloudsCallback(
    std_srvs::Empty::Request& /*request*/, std_srvs::Empty::Response&
    /*response*/) {  // NOLINT
  publishPointclouds();
  return true;
}

bool TsdfServer::publishTsdfMapCallback(std_srvs::Empty::Request& /*request*/,
                                        std_srvs::Empty::Response&
                                        /*response*/) {  // NOLINT
  publishMap();
  return true;
}

bool TsdfServer::performRayCastingCallback(
    voxblox_msgs::RayCasting::Request& request,      // NOLINT
    voxblox_msgs::RayCasting::Response& response) {  // NOLINT
  // Check if the request is valid
  if (request.start_points.size() != request.end_points.size()) {
    ROS_WARN_STREAM(
        "Requested ray casting without providing an equal number of start and "
        "end points. "
            << request.start_points.size() << " start points vs "
            << request.end_points.size() << " end points.";);
    return false;
  }
  if (request.start_points.empty()) {
    ROS_WARN_STREAM(
        "Requested ray casting without providing any start and end points.");
    return false;
  }

  // Keep track of failed rays s.t. an informative error msg can be printed
  std::stringstream failed_rays_msg;

  // Find the intersections for all the requested rays
  for (size_t idx = 0; idx < request.start_points.size(); idx++) {
    Point start_point, end_point;
    pointMsgToKindr(request.start_points[idx], &start_point);
    pointMsgToKindr(request.end_points[idx], &end_point);

    Point intersection_point;
    // NOTE: The bearing_vector does not need to be normalized,
    //       since getSurfaceDistanceAlongRay() already does this
    Point bearing_vector = end_point - start_point;
    float max_distance = bearing_vector.norm();
    if (!getSurfaceDistanceAlongRay(tsdf_map_->getTsdfLayer(),
            start_point, bearing_vector, max_distance, &intersection_point)) {
      failed_rays_msg << start_point << " -> " << end_point << "\n";
      // TODO(victorr): Decide on a clear, common convention to
      //                communicate ray casting failure
      intersection_point = end_point;
    }

    geometry_msgs::Point intersection_point_msg;
    tf::pointEigenToMsg(intersection_point.cast<double>(),
                     intersection_point_msg);
    response.surface_intersection_points.push_back(intersection_point_msg);
  }

  if (!failed_rays_msg.str().empty()) {
    ROS_WARN_STREAM("Failed to find intersection for rays:\n"
                    << failed_rays_msg.str());
  }

  return true;
}

void TsdfServer::updateMeshEvent(const ros::TimerEvent& /*event*/) {
  updateMesh();
}

void TsdfServer::publishMapEvent(const ros::TimerEvent& /*event*/) {
  publishMap();
}

void TsdfServer::clear() {
  tsdf_map_->getTsdfLayerPtr()->removeAllBlocks();
  mesh_layer_->clear();
#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
  block_contributors_.clear();
  current_source_pixels_.clear();
  {
    std::lock_guard<std::mutex> lock(voxel_pixel_contributors_mutex_);
    voxel_pixel_contributors_.clear();
  }
#endif

  // Publish a message to reset the map to all subscribers.
  if (publish_tsdf_map_) {
    constexpr bool kResetRemoteMap = true;
    publishMap(kResetRemoteMap);
  }
}

void TsdfServer::tsdfMapCallback(const voxblox_msgs::Layer& layer_msg) {
  timing::Timer receive_map_timer("map/receive_tsdf");

  bool success =
      deserializeMsgToLayer<TsdfVoxel>(layer_msg, tsdf_map_->getTsdfLayerPtr());

  if (!success) {
    ROS_ERROR_THROTTLE(10, "Got an invalid TSDF map message!");
  } else {
    ROS_INFO_ONCE("Got an TSDF map from ROS topic!");
    if (publish_pointclouds_on_update_) {
      publishPointclouds();
    }
  }
}


//*****Rebuild Code [Teammate's hardcoded version] *******/

// Define a separate struct for teammate's function to avoid conflict
namespace {
  struct HardcodedPose {
    ros::Time timestamp;
    voxblox::Transformation T_G_C;
    HardcodedPose(ros::Time ts, const voxblox::Transformation& transform)
        : timestamp(ts), T_G_C(transform) {}
  };
}

// [FIXED] Updated to match the data format: timestamp x y z qx qy qz qw
bool loadHardcodedTrajectory(const std::string& path, std::vector<HardcodedPose>& traj) {
  std::ifstream file(path);
  if (!file.is_open()) {
    ROS_ERROR("Failed to open trajectory file: %s", path.c_str());
    return false;
  }

  std::string line;
  while (std::getline(file, line)) {
    if (line.empty() || line[0] == '#') continue; // Robustness check

    std::istringstream ss(line);
    double stamp_dbl;
    float qw, qx, qy, qz, tx, ty, tz;

    // [FIXED] Correct format based on SaveOptimizationData: Timestamp tx ty tz qx qy qz qw
    // Also added support for skipping ID if present

    // Try to peek if the first number is small (ID) or huge (Timestamp)
    // Actually, simpler logic: standard TUM format vs format with ID
    // We will try standard first: stamp tx ty tz qx qy qz qw

    if (!(ss >> stamp_dbl >> tx >> ty >> tz >> qx >> qy >> qz >> qw)) {
      continue;
    }

    ros::Time timestamp;
    if (stamp_dbl > 1e15) {
      timestamp.fromNSec(static_cast<uint64_t>(stamp_dbl));
    } else {
      timestamp.fromSec(stamp_dbl); // Fallback if seconds
    }

    Eigen::Quaternionf q(qw, qx, qy, qz);
    q.normalize();
    Eigen::Vector3f t(tx, ty, tz);

    // Convert to voxblox::Transformation
    voxblox::Transformation T_G_C(q.cast<voxblox::FloatingPoint>(),
                                   t.cast<voxblox::FloatingPoint>());

    traj.emplace_back(timestamp, T_G_C);
  }
  return true;
}

bool TsdfServer::triggerRebuildCallback(std_srvs::Empty::Request& request,
  std_srvs::Empty::Response& response) {

  clear();  // removeAllBlocks + mesh_layer_->clear()

  std::vector<HardcodedPose> optimized;
  if (!loadHardcodedTrajectory("/usr/home/ws/src/maplab/dependencies/internal/voxblox/voxblox_ros/launch/optimized_poses/corrected_poses.txt", optimized)) {
    ROS_ERROR("Could not load optimized poses.");
    return true;
  }
  std::sort(optimized.begin(), optimized.end(),
            [](auto& a, auto& b){ return a.timestamp < b.timestamp; });

  rosbag::Bag bag;
  try {
    bag.open("/usr/home/ws/src/maplab/dependencies/internal/voxblox/bags/12_07_thoth_points.bag", rosbag::bagmode::Read);
  } catch (rosbag::BagException& e) {
    ROS_ERROR("Failed to open bag: %s", e.what());
    return true;
  }
  rosbag::View view(bag, rosbag::TopicQuery("/thoth/forward/depth/points"));

  size_t pose_idx = 0;

  accumulated_tsdf_integrate_sec_ = 0.0;
  double total_integrate_sec = 0.0;  // pure algorithm time

  ros::WallTime t_start = ros::WallTime::now();

  BOOST_FOREACH(rosbag::MessageInstance const& m, view) {
    if (pose_idx >= optimized.size()) break;

    auto pc_msg = m.instantiate<sensor_msgs::PointCloud2>();
    if (!pc_msg) continue;

    ros::Time t_pc = pc_msg->header.stamp;
    const ros::Time& t_pose = optimized[pose_idx].timestamp;
    ros::Duration d = t_pc - t_pose;

    // If the cloud is “early,” skip forward
    if (d.toSec() < -0.05) continue;
    // If it’s “late,” maybe we missed it: advance the pose index
    if (d.toSec() > +0.05) {
      pose_idx++;
      continue;
    }

    // **Match found**: integrate with optimized[pose_idx].T_G_C
    processPointCloudMessageAndInsert(
        pc_msg,
        optimized[pose_idx].T_G_C,
        /*is_freespace=*/false);

    pose_idx++;
  }

  ros::WallTime t_end = ros::WallTime::now();
  double elapsed = (t_end - t_start).toSec();

  bag.close();

  // res->success = true;
  std::ostringstream oss;
  oss << "Rebuild done in " << elapsed << " s ("
      << optimized.size() << " clouds integrated).";
  ROS_INFO_STREAM(oss.str());
  return true;
}

bool TsdfServer::TriggerMeshWarpCallback(std_srvs::Empty::Request& request,
  std_srvs::Empty::Response& response) {
  if (!tsdf_map_ || !tsdf_map_->getTsdfLayerPtr()) {
    ROS_WARN("TSDF layer not initialized.");
    return true;
  }

  generateMesh();
  ROS_INFO("Mesh extracted and saved.");
  return true;
}


// [Added] Jixian: Flexible Trajectory Loading (TUM format: ts tx ty tz qx qy qz qw)
// ========================================================

bool TsdfServer::loadTrajectoryTUM(const std::string& path,
                                   std::vector<PoseStamped>& trajectory) {
  std::ifstream file(path);
  if (!file.is_open()) {
    ROS_ERROR("[Jixian] Cannot open trajectory: %s", path.c_str());
    return false;
  }

  trajectory.clear();
  std::string line;

  while (std::getline(file, line)) {
    if (line.empty() || line[0] == '#') continue;

    std::istringstream ss(line);
    double col1, col2, col3, col4, col5, col6, col7, col8, col9;

    // Check if we have 9 columns (ID first) or 8 columns (Timestamp first)
    // This handles both SaveOptimizationData output (with ID) and standard TUM

    ss >> col1 >> col2 >> col3 >> col4 >> col5 >> col6 >> col7 >> col8;

    double timestamp_val;
    float tx, ty, tz, qx, qy, qz, qw;

    // Heuristic: If col1 is huge (1e18 or 1e9), it's a timestamp -> 8 columns
    // If col1 is small (0, 1, 2...), it's an ID -> 9 columns

    if (col1 > 1e8) {
       // 8 columns: Timestamp tx ty tz qx qy qz qw
       timestamp_val = col1;
       tx = col2; ty = col3; tz = col4;
       qx = col5; qy = col6; qz = col7; qw = col8;
    } else {
       // 9 columns: ID Timestamp tx ty tz qx qy qz qw
       // We need to read one more column
       if (!(ss >> col9)) continue;
       timestamp_val = col2;
       tx = col3; ty = col4; tz = col5;
       qx = col6; qy = col7; qz = col8; qw = col9;
    }

    ros::Time ros_time;
    if (timestamp_val > 1e15) {
      ros_time.fromNSec(static_cast<uint64_t>(timestamp_val));
    } else {
      ros_time.fromSec(timestamp_val);
    }

    Eigen::Quaternionf q(qw, qx, qy, qz);
    q.normalize();
    Eigen::Vector3f t(tx, ty, tz);

    voxblox::Transformation T_G_C(
        q.cast<voxblox::FloatingPoint>(),
        t.cast<voxblox::FloatingPoint>());

    trajectory.emplace_back(ros_time, T_G_C);
  }

  std::sort(trajectory.begin(), trajectory.end(),
            [](const PoseStamped& a, const PoseStamped& b) {
              return a.timestamp < b.timestamp;
            });

  ROS_INFO("[Jixian] Loaded %zu poses (Auto-detected format)", trajectory.size());
  return !trajectory.empty();
}

// [Added] Jixian: Pose Interpolation Helper
voxblox::Transformation interpolatePose(const ros::Time& t_query,
                                       const TsdfServer::PoseStamped& p1,
                                       const TsdfServer::PoseStamped& p2) {
    double t1 = p1.timestamp.toSec();
    double t2 = p2.timestamp.toSec();
    double t = t_query.toSec();

    // Safety check
    if (t <= t1) return p1.T_G_C;
    if (t >= t2) return p2.T_G_C;
    if (std::abs(t2 - t1) < 1e-6) return p1.T_G_C;

    double alpha = (t - t1) / (t2 - t1);

    // Interpolate translation (LERP)
    voxblox::Point pos = (1.0 - alpha) * p1.T_G_C.getPosition() +
                         alpha * p2.T_G_C.getPosition();

    // Interpolate rotation (SLERP)
    Eigen::Quaternionf q1 = p1.T_G_C.getRotation().toImplementation();
    Eigen::Quaternionf q2 = p2.T_G_C.getRotation().toImplementation();
    Eigen::Quaternionf qi = q1.slerp(static_cast<float>(alpha), q2);
    voxblox::Rotation rot(qi);


    return voxblox::Transformation(rot, pos);
}

// [Added] Jixian: Build TSDF from Bag with Interpolation
bool TsdfServer::buildTsdfFromBagInterp(
    const std::string& bag_path,
    const std::string& pointcloud_topic,
    const std::vector<PoseStamped>& trajectory) {
#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
  configureItem1VoxelUpdateCallback();
#endif

  rosbag::Bag bag;
  try {
    bag.open(bag_path, rosbag::bagmode::Read);
  } catch (const rosbag::BagException& e) {
    ROS_ERROR("[Jixian] Cannot open bag: %s", e.what());
    return false;
  }

  ROS_INFO("[Jixian] Opened bag: %s", bag_path.c_str());
  ROS_INFO("[Jixian] Topic: %s", pointcloud_topic.c_str());

  if (trajectory.size() < 2u) {
    ROS_ERROR("[Jixian] Trajectory too short for interpolation (size=%zu)",
              trajectory.size());
    bag.close();
    return false;
  }

  const double pose_span_tol = 1e-3;  // exact-match tolerance of Voxblox's transform lookup
  const double view_margin_sec = 0.2;
  // The bag view is selected in record time, the trajectory is in header time.
  double bag_to_header_time_offset_sec = 0.0;
  {
    rosbag::View offset_view(bag, rosbag::TopicQuery(pointcloud_topic));
    size_t offset_samples = 0u;
    for (const rosbag::MessageInstance& message : offset_view) {
      const sensor_msgs::PointCloud2::ConstPtr cloud =
          message.instantiate<sensor_msgs::PointCloud2>();
      if (!cloud) continue;
      bag_to_header_time_offset_sec +=
          message.getTime().toSec() - cloud->header.stamp.toSec();
      if (++offset_samples >= 10u) break;
    }
    if (offset_samples > 0u) {
      bag_to_header_time_offset_sec /=
          static_cast<double>(offset_samples);
    }
  }
  ros::Time view_start;
  ros::Time view_end;
  view_start.fromSec(trajectory.front().timestamp.toSec() +
                     bag_to_header_time_offset_sec - view_margin_sec);
  view_end.fromSec(trajectory.back().timestamp.toSec() +
                   bag_to_header_time_offset_sec + view_margin_sec);
  if (view_start.toSec() < 0.0) {
    view_start.fromSec(0.0);
  }

  std::vector<std::string> topics;
  topics.push_back(pointcloud_topic);
  rosbag::View view(bag, rosbag::TopicQuery(topics), view_start, view_end);

  ROS_INFO("[Jixian] Bag view window: %.6f -> %.6f",
           view_start.toSec(), view_end.toSec());
  ROS_INFO("[Jixian] Found %zu messages", static_cast<size_t>(view.size()));

  size_t pose_idx = 0;
  size_t integrated = 0;

  accumulated_tsdf_integrate_sec_ = 0.0;  // reset before loop
  auto t_start = std::chrono::steady_clock::now();

  BOOST_FOREACH(rosbag::MessageInstance const& m, view) {
    if (pose_idx >= trajectory.size() - 1) break;

    sensor_msgs::PointCloud2::Ptr pc_msg =
        m.instantiate<sensor_msgs::PointCloud2>();
    if (!pc_msg) continue;

    ros::Time t_pc = pc_msg->header.stamp;

    // Find the interval [pose_idx, pose_idx+1] that contains t_pc
    while (pose_idx < trajectory.size() - 2) {
      if (trajectory[pose_idx + 1].timestamp > t_pc) {
          break; // Found the interval
      }
      pose_idx++;
    }

    // Every cloud inside the trajectory span is integrated with the pose interpolated between its two neighbouring
    // poses, as Voxblox does for TF poses; a cloud outside the span has no pose and is skipped.
    if ((trajectory.front().timestamp - t_pc).toSec() > pose_span_tol ||
        (t_pc - trajectory.back().timestamp).toSec() > pose_span_tol) {
      continue;
    }

    voxblox::Transformation T_G_C_interp = interpolatePose(
        t_pc, trajectory[pose_idx], trajectory[pose_idx+1]);
#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
    int contributor_kf_idx = -1;
    if (collect_block_contributors_) {
      const double diff1 = std::abs((t_pc - trajectory[pose_idx].timestamp).toSec());
      const double diff2 = std::abs((t_pc - trajectory[pose_idx+1].timestamp).toSec());
      contributor_kf_idx =
          (diff1 <= diff2) ? static_cast<int>(pose_idx)
                           : static_cast<int>(pose_idx + 1u);
    }
#endif


    // Integrate point cloud with interpolated pose
#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
    if (collect_block_contributors_) {
      resetTsdfMeshUpdatedFlags();
    }
#endif
    processPointCloudMessageAndInsert(pc_msg, T_G_C_interp, false);
#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
    if (collect_block_contributors_) {
      recordUpdatedTsdfBlocksForKeyframe(contributor_kf_idx);
    }
#endif

    // Integrate point cloud with interpolated pose
    // processPointCloudMessageAndInsert(pc_msg, T_G_C_interp, false);

    integrated++;

    if (integrated % 50 == 0) {
      double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
      ROS_INFO("[Jixian] %zu frames processed, speed: %.1f fps",
               integrated, integrated/elapsed);
    }
  }

  bag.close();

  double total_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

  ROS_INFO("========================================");
  ROS_INFO("[Jixian] Build Complete! Time: %.4f seconds, Frames: %zu", total_time, integrated);
  ROS_INFO("========================================");

  {
    std::ofstream ofs("/tmp/voxblox_pure_time.txt");
    ofs << "pure_tsdf_integrate " << accumulated_tsdf_integrate_sec_ << std::endl;
    ofs << "wall_time " << total_time << std::endl;
    ofs << "frames " << integrated << std::endl;
    ofs.close();
  }

  return integrated > 0;
}

bool TsdfServer::buildTsdfFromDepthBagInterp(
    const std::string& bag_path,
    const std::string& depth_topic,
    const std::string& camera_info_topic,
    const std::vector<PoseStamped>& trajectory,
    bool live_visualization,
    size_t live_publish_stride,
    const std::string& color_topic,
    const std::string& color_info_topic,
    const std::string& support_cache_path,
    const std::string& persistent_kf_cache_path,
    const std::vector<PoseStamped>& cache_keyframes) {
#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
  configureItem1VoxelUpdateCallback();
#endif

  rosbag::Bag bag;
  try {
    bag.open(bag_path, rosbag::bagmode::Read);
  } catch (const rosbag::BagException& e) {
    ROS_ERROR("[Jixian] Cannot open bag: %s", e.what());
    return false;
  }

  ROS_INFO("[Jixian] Opened bag: %s", bag_path.c_str());
  ROS_INFO("[Jixian] Depth topic: %s", depth_topic.c_str());
  ROS_INFO("[Jixian] CameraInfo topic: %s", camera_info_topic.c_str());
  const bool use_rgb = !color_topic.empty() && !color_info_topic.empty();
  const bool record_online_support = !support_cache_path.empty();
  const bool record_persistent_kf_cache =
      !persistent_kf_cache_path.empty() && !cache_keyframes.empty();
  if (use_rgb) {
    ROS_INFO("[WarpVox] RGB vertex colors: %s", color_topic.c_str());
  }
  if (record_online_support) {
    ROS_INFO("[WarpVox] Bounded support snapshot: %s",
             support_cache_path.c_str());
  }
  if (record_persistent_kf_cache) {
    ROS_INFO("[WarpVox] Persistent KF RGB-D cache: %s (%zu targets)",
             persistent_kf_cache_path.c_str(), cache_keyframes.size());
  }

  if (trajectory.size() < 2u) {
    ROS_ERROR("[Jixian] Trajectory too short for interpolation (size=%zu)",
              trajectory.size());
    bag.close();
    return false;
  }

  const double pose_span_tol = 1e-3;  // exact-match tolerance of Voxblox's transform lookup
  const double support_pose_tol = 0.1;  // support snapshots come from frames next to a keyframe
  const double end_time_tolerance_sec = 0.2;
  const double view_margin_sec = 0.2;
  // The bag view is selected in record time, the trajectory is in header time.
  double bag_to_header_time_offset_sec = 0.0;
  {
    rosbag::View offset_view(bag, rosbag::TopicQuery(depth_topic));
    size_t offset_samples = 0u;
    for (const rosbag::MessageInstance& message : offset_view) {
      const sensor_msgs::Image::ConstPtr image =
          message.instantiate<sensor_msgs::Image>();
      if (!image) continue;
      bag_to_header_time_offset_sec +=
          message.getTime().toSec() - image->header.stamp.toSec();
      if (++offset_samples >= 10u) break;
    }
    if (offset_samples > 0u) {
      bag_to_header_time_offset_sec /=
          static_cast<double>(offset_samples);
    }
  }
  ros::Time view_start;
  ros::Time view_end;
  view_start.fromSec(trajectory.front().timestamp.toSec() +
                     bag_to_header_time_offset_sec - view_margin_sec);
  view_end.fromSec(trajectory.back().timestamp.toSec() +
                   bag_to_header_time_offset_sec + view_margin_sec);
  if (view_start.toSec() < 0.0) {
    view_start.fromSec(0.0);
  }

  std::vector<std::string> topics;
  topics.push_back(depth_topic);
  topics.push_back(camera_info_topic);
  if (use_rgb) {
    topics.push_back(color_topic);
    topics.push_back(color_info_topic);
  }
  rosbag::View view(bag, rosbag::TopicQuery(topics), view_start, view_end);

  ROS_INFO("[Jixian] Bag view window: %.6f -> %.6f",
           view_start.toSec(), view_end.toSec());
  ROS_INFO("[Jixian] Found %zu messages (depth/camera%s)",
           static_cast<size_t>(view.size()), use_rgb ? "+RGB" : "");

  size_t pose_idx = 0;
  size_t integrated = 0;
  const ros::Time trajectory_end_time = trajectory.back().timestamp;
  constexpr float kMinDepthM = 0.1f;
  constexpr float kMaxDepthM = 10.0f;

  accumulated_tsdf_integrate_sec_ = 0.0;
  auto t_start = std::chrono::steady_clock::now();

  sensor_msgs::CameraInfo::ConstPtr latest_info;
  sensor_msgs::CameraInfo::ConstPtr latest_color_info;
  sensor_msgs::CompressedImage::ConstPtr latest_color;
  std::deque<sensor_msgs::CompressedImage::ConstPtr> recent_colors;

  warpvox::PersistentKfRgbdCache persistent_kf_cache;
  size_t persistent_target_idx = 0u;
  size_t persistent_appended = 0u;
  size_t persistent_missed = 0u;
  std::vector<int64_t> persistent_pending_color_targets;
  bool persistent_cache_changed = false;
  if (record_persistent_kf_cache) {
    try {
      persistent_kf_cache =
          warpvox::PersistentKfRgbdCache::load(persistent_kf_cache_path);
    } catch (const std::exception& e) {
      ROS_ERROR("[WarpVox] Cannot load persistent KF cache: %s", e.what());
      bag.close();
      return false;
    }
    if (!persistent_kf_cache.records.empty() &&
        (persistent_kf_cache.depth_topic != depth_topic ||
         persistent_kf_cache.color_topic != color_topic)) {
      ROS_ERROR("[WarpVox] Persistent KF cache topics do not match this run.");
      bag.close();
      return false;
    }
    persistent_kf_cache.depth_topic = depth_topic;
    persistent_kf_cache.color_topic = color_topic;
    if (!persistent_kf_cache.has_time_offset) {
      persistent_kf_cache.bag_to_header_time_offset_sec =
          bag_to_header_time_offset_sec;
      persistent_kf_cache.has_time_offset = true;
      persistent_cache_changed = true;
    }
  }

  int support_pixel_stride = 8;
  int support_capacity_per_cell = 15;
  nh_private_.param("warpvox_support_pixel_stride",
                    support_pixel_stride, support_pixel_stride);
  nh_private_.param("warpvox_support_capacity_per_cell",
                    support_capacity_per_cell, support_capacity_per_cell);
  support_pixel_stride = std::max(1, support_pixel_stride);
  support_capacity_per_cell = std::max(1, support_capacity_per_cell);
  std::unique_ptr<warpvox::BoundedSupportCache> online_support;
  if (record_online_support) {
    online_support.reset(new warpvox::BoundedSupportCache(
        static_cast<double>(tsdf_map_->getTsdfLayer().voxel_size()),
        static_cast<size_t>(support_capacity_per_cell)));
  }
  size_t last_support_pose_idx = std::numeric_limits<size_t>::max();
  size_t colored_points = 0;
  size_t total_points = 0;

  double rgb_tx = 0.0, rgb_ty = 0.0, rgb_tz = 0.0;
  double rgb_qx = 0.0, rgb_qy = 0.0, rgb_qz = 0.0, rgb_qw = 1.0;
  nh_private_.param("rgb_depth_to_color_tx", rgb_tx, rgb_tx);
  nh_private_.param("rgb_depth_to_color_ty", rgb_ty, rgb_ty);
  nh_private_.param("rgb_depth_to_color_tz", rgb_tz, rgb_tz);
  nh_private_.param("rgb_depth_to_color_qx", rgb_qx, rgb_qx);
  nh_private_.param("rgb_depth_to_color_qy", rgb_qy, rgb_qy);
  nh_private_.param("rgb_depth_to_color_qz", rgb_qz, rgb_qz);
  nh_private_.param("rgb_depth_to_color_qw", rgb_qw, rgb_qw);
  Eigen::Quaterniond q_color_depth(rgb_qw, rgb_qx, rgb_qy, rgb_qz);
  if (q_color_depth.norm() < 1e-9) q_color_depth = Eigen::Quaterniond::Identity();
  q_color_depth.normalize();
  const Eigen::Matrix3d R_color_depth = q_color_depth.toRotationMatrix();
  const Eigen::Vector3d t_color_depth(rgb_tx, rgb_ty, rgb_tz);

  const auto topic_matches = [](const std::string& recorded,
                                const std::string& expected) {
    return recorded == expected || ("/" + recorded) == expected;
  };

  BOOST_FOREACH(rosbag::MessageInstance const& m, view) {
    if (topic_matches(m.getTopic(), camera_info_topic)) {
      sensor_msgs::CameraInfo::ConstPtr info =
          m.instantiate<sensor_msgs::CameraInfo>();
      if (info) {
        latest_info = info;
      }
      continue;
    }
    if (use_rgb && topic_matches(m.getTopic(), color_info_topic)) {
      sensor_msgs::CameraInfo::ConstPtr info =
          m.instantiate<sensor_msgs::CameraInfo>();
      if (info) latest_color_info = info;
      continue;
    }
    if (use_rgb && topic_matches(m.getTopic(), color_topic)) {
      sensor_msgs::CompressedImage::ConstPtr color_msg =
          m.instantiate<sensor_msgs::CompressedImage>();
      if (color_msg) {
        latest_color = color_msg;
        recent_colors.push_back(color_msg);
        constexpr size_t kMaximumBufferedColorFrames = 128u;
        while (recent_colors.size() > kMaximumBufferedColorFrames) {
          recent_colors.pop_front();
        }
        const int64_t color_ns =
            static_cast<int64_t>(color_msg->header.stamp.toNSec());
        auto pending_it = persistent_pending_color_targets.begin();
        while (pending_it != persistent_pending_color_targets.end()) {
          auto record_it = persistent_kf_cache.records.find(*pending_it);
          if (record_it == persistent_kf_cache.records.end()) {
            pending_it = persistent_pending_color_targets.erase(pending_it);
            continue;
          }
          warpvox::PersistentKfRgbdRecord& record = record_it->second;
          const double color_delta_sec =
              static_cast<double>(color_ns - record.depth_header_ns) * 1e-9;
          if (std::abs(color_delta_sec) <= 0.10) {
            record.color_header_ns = color_ns;
            record.color_format = color_msg->format;
            record.color_data = color_msg->data;
            persistent_cache_changed = true;
            pending_it = persistent_pending_color_targets.erase(pending_it);
          } else if (color_delta_sec > 0.10) {
            pending_it = persistent_pending_color_targets.erase(pending_it);
          } else {
            ++pending_it;
          }
        }
      }
      continue;
    }
    if (!topic_matches(m.getTopic(), depth_topic)) continue;

    sensor_msgs::Image::ConstPtr depth_msg = m.instantiate<sensor_msgs::Image>();
    if (!depth_msg) {
      continue;
    }

    const ros::Time t_depth = depth_msg->header.stamp;
    if (record_persistent_kf_cache) {
      const double message_bag_time = m.getTime().toSec();
      while (persistent_target_idx < cache_keyframes.size()) {
        const int64_t target_us = static_cast<int64_t>(std::llround(
            cache_keyframes[persistent_target_idx].timestamp.toSec() * 1e6));
        const auto cached_it = persistent_kf_cache.records.find(target_us);
        const bool cached_record_complete =
            cached_it != persistent_kf_cache.records.end() &&
            (!use_rgb || !cached_it->second.color_data.empty());
        if (cached_record_complete) {
          ++persistent_target_idx;
          continue;
        }
        const double target_bag_time =
            cache_keyframes[persistent_target_idx].timestamp.toSec() +
            persistent_kf_cache.bag_to_header_time_offset_sec;
        if (message_bag_time > target_bag_time + 0.05) {
          ++persistent_missed;
          ++persistent_target_idx;
          continue;
        }
        if (message_bag_time >= target_bag_time - 0.05) {
          warpvox::PersistentKfRgbdRecord record;
          record.target_timestamp_us = target_us;
          record.depth_header_ns =
              static_cast<int64_t>(depth_msg->header.stamp.toNSec());
          record.depth_width = depth_msg->width;
          record.depth_height = depth_msg->height;
          record.depth_step = depth_msg->step;
          record.depth_encoding = depth_msg->encoding;
          record.depth_data = depth_msg->data;
          sensor_msgs::CompressedImage::ConstPtr nearest_color;
          double nearest_color_delta_sec =
              std::numeric_limits<double>::infinity();
          for (const auto& color_candidate : recent_colors) {
            const double delta_sec =
                std::abs((color_candidate->header.stamp - t_depth).toSec());
            if (delta_sec < nearest_color_delta_sec) {
              nearest_color_delta_sec = delta_sec;
              nearest_color = color_candidate;
            }
          }
          if (nearest_color && nearest_color_delta_sec <= 0.10) {
            record.color_header_ns =
                static_cast<int64_t>(nearest_color->header.stamp.toNSec());
            record.color_format = nearest_color->format;
            record.color_data = nearest_color->data;
          }
          persistent_kf_cache.records[target_us] = std::move(record);
          if (use_rgb &&
              persistent_kf_cache.records[target_us].color_data.empty()) {
            persistent_pending_color_targets.push_back(target_us);
          }
          ++persistent_appended;
          ++persistent_target_idx;
          persistent_cache_changed = true;
        }
        break;
      }
    }
    // Persistent support records describe the sensor stream, not whether this
    // particular frame is currently eligible for Voxblox integration.
    if (!latest_info) {
      continue;
    }
    if (pose_idx >= trajectory.size() - 1) {
      break;
    }
    if ((t_depth - trajectory_end_time).toSec() > end_time_tolerance_sec) {
      ROS_INFO("[Jixian] Reached trajectory end at %.6f, stop scanning bag at %.6f",
               trajectory_end_time.toSec(), t_depth.toSec());
      break;
    }

    while (pose_idx < trajectory.size() - 2) {
      if (trajectory[pose_idx + 1].timestamp > t_depth) {
        break;
      }
      pose_idx++;
    }

    // Every frame inside the trajectory span is integrated with the pose interpolated between its two neighbouring
    // poses, as Voxblox does for TF poses; a frame outside the span has no pose and is skipped.
    if ((trajectory.front().timestamp - t_depth).toSec() > pose_span_tol ||
        (t_depth - trajectory_end_time).toSec() > pose_span_tol) {
      continue;
    }
    double diff1 = std::abs((t_depth - trajectory[pose_idx].timestamp).toSec());
    double diff2 =
        std::abs((t_depth - trajectory[pose_idx + 1].timestamp).toSec());

    voxblox::Transformation T_G_C_interp =
        interpolatePose(t_depth, trajectory[pose_idx], trajectory[pose_idx + 1]);
    const size_t nearest_pose_idx =
        (diff1 <= diff2) ? pose_idx : pose_idx + 1u;
    const bool record_this_support_frame =
        online_support && nearest_pose_idx != last_support_pose_idx &&
        std::min(diff1, diff2) <= support_pose_tol;
#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
    int contributor_kf_idx = -1;
    if (collect_pixel_provenance_ || collect_block_contributors_) {
      contributor_kf_idx =
          (diff1 <= diff2) ? static_cast<int>(pose_idx)
                           : static_cast<int>(pose_idx + 1u);
    }
#endif

    cv::Mat color_image;
    bool color_frame_valid = false;
    if (use_rgb && latest_color && latest_color_info &&
        std::abs((latest_color->header.stamp - t_depth).toSec()) <= 0.001) {
      const cv::Mat encoded(
          1, static_cast<int>(latest_color->data.size()), CV_8UC1,
          const_cast<uint8_t*>(latest_color->data.data()));
      color_image = cv::imdecode(encoded, cv::IMREAD_COLOR);
      color_frame_valid = !color_image.empty();
    }

    const int width = static_cast<int>(depth_msg->width);
    const int height = static_cast<int>(depth_msg->height);
    if (width <= 0 || height <= 0) {
      continue;
    }

    const float fx = static_cast<float>(latest_info->K[0]);
    const float fy = static_cast<float>(latest_info->K[4]);
    const float cx = static_cast<float>(latest_info->K[2]);
    const float cy = static_cast<float>(latest_info->K[5]);
    if (fx <= 1e-6f || fy <= 1e-6f) {
      continue;
    }
    if (online_support && !online_support->hasCameraModel()) {
      online_support->setCameraModel(fx, fy, cx, cy, width, height);
    }

    Pointcloud points_C;
    Colors colors;
#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
    std::vector<SourcePixel> source_pixels;
#endif
    points_C.reserve(static_cast<size_t>(width * height / 4));
    colors.reserve(static_cast<size_t>(width * height / 4));
#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
    if (collect_pixel_provenance_) {
      source_pixels.reserve(static_cast<size_t>(width * height / 4));
    }
#endif

    const auto append_depth_point = [&](int u, int v, float z) {
      const float x = (static_cast<float>(u) - cx) * z / fx;
      const float y = (static_cast<float>(v) - cy) * z / fy;
      const Point point_C(x, y, z);
      points_C.push_back(point_C);

      Color point_color(255u, 255u, 255u, 255u);
      if (color_frame_valid) {
        const Eigen::Vector3d point_color_camera =
            R_color_depth * Eigen::Vector3d(x, y, z) + t_color_depth;
        if (point_color_camera.z() > 1e-6) {
          const double xn = point_color_camera.x() / point_color_camera.z();
          const double yn = point_color_camera.y() / point_color_camera.z();
          const double r2 = xn * xn + yn * yn;
          const double k1 = latest_color_info->D.size() > 0
                                ? latest_color_info->D[0] : 0.0;
          const double k2 = latest_color_info->D.size() > 1
                                ? latest_color_info->D[1] : 0.0;
          const double p1 = latest_color_info->D.size() > 2
                                ? latest_color_info->D[2] : 0.0;
          const double p2 = latest_color_info->D.size() > 3
                                ? latest_color_info->D[3] : 0.0;
          const double k3 = latest_color_info->D.size() > 4
                                ? latest_color_info->D[4] : 0.0;
          const double radial = 1.0 + k1 * r2 + k2 * r2 * r2 +
                                k3 * r2 * r2 * r2;
          const double xd = xn * radial + 2.0 * p1 * xn * yn +
                            p2 * (r2 + 2.0 * xn * xn);
          const double yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) +
                            2.0 * p2 * xn * yn;
          const int color_u = static_cast<int>(std::lround(
              latest_color_info->K[0] * xd + latest_color_info->K[2]));
          const int color_v = static_cast<int>(std::lround(
              latest_color_info->K[4] * yd + latest_color_info->K[5]));
          if (color_u >= 0 && color_u < color_image.cols &&
              color_v >= 0 && color_v < color_image.rows) {
            const cv::Vec3b bgr = color_image.at<cv::Vec3b>(color_v, color_u);
            point_color = Color(bgr[2], bgr[1], bgr[0], 255u);
            ++colored_points;
          }
        }
      }
      colors.push_back(point_color);
      ++total_points;

      if (record_this_support_frame &&
          (u % support_pixel_stride) == 0 &&
          (v % support_pixel_stride) == 0) {
        const Point point_G = T_G_C_interp * point_C;
        warpvox::TimestampedSupport sample;
        sample.timestamp_ns = static_cast<int64_t>(t_depth.toNSec());
        sample.u = static_cast<float>(u);
        sample.v = static_cast<float>(v);
        sample.depth_m = z;
        sample.quality = 1.0f;
        online_support->observe(point_G.x(), point_G.y(), point_G.z(), sample);
      }
#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
      if (collect_pixel_provenance_) {
        source_pixels.emplace_back(contributor_kf_idx, u, v, z);
      }
#endif
    };

    if (depth_msg->encoding == sensor_msgs::image_encodings::TYPE_16UC1 ||
        depth_msg->encoding == "16UC1") {
      for (int v = 0; v < height; ++v) {
        const uint8_t* row_ptr = &depth_msg->data[v * depth_msg->step];
        for (int u = 0; u < width; ++u) {
          const uint16_t d_raw =
              *(reinterpret_cast<const uint16_t*>(row_ptr + u * sizeof(uint16_t)));
          if (d_raw == 0u) {
            continue;
          }
          const float z = static_cast<float>(d_raw) * 0.001f;
          if (!std::isfinite(z) || z < kMinDepthM || z > kMaxDepthM) {
            continue;
          }
          append_depth_point(u, v, z);
        }
      }
    } else if (depth_msg->encoding == sensor_msgs::image_encodings::TYPE_32FC1 ||
               depth_msg->encoding == "32FC1") {
      for (int v = 0; v < height; ++v) {
        const uint8_t* row_ptr = &depth_msg->data[v * depth_msg->step];
        for (int u = 0; u < width; ++u) {
          const float z = *(reinterpret_cast<const float*>(row_ptr + u * sizeof(float)));
          if (!std::isfinite(z) || z < kMinDepthM || z > kMaxDepthM) {
            continue;
          }
          append_depth_point(u, v, z);
        }
      }
    } else {
      static bool warned = false;
      if (!warned) {
        ROS_WARN("[Jixian] Unsupported depth encoding: %s", depth_msg->encoding.c_str());
        warned = true;
      }
      continue;
    }

    if (points_C.empty()) {
      continue;
    }
    if (record_this_support_frame) last_support_pose_idx = nearest_pose_idx;

    auto integrate_start = std::chrono::steady_clock::now();
#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
    if (collect_block_contributors_) {
      resetTsdfMeshUpdatedFlags();
    }
    if (collect_pixel_provenance_) {
      current_source_pixels_.swap(source_pixels);
    }
#endif
    integratePointcloud(T_G_C_interp, points_C, colors, false);
#if VOXBLOX_ENABLE_ITEM1_PROVENANCE
    if (collect_pixel_provenance_) {
      current_source_pixels_.clear();
    }
    if (collect_block_contributors_) {
      recordUpdatedTsdfBlocksForKeyframe(contributor_kf_idx);
    }
#endif
    auto integrate_end = std::chrono::steady_clock::now();
    accumulated_tsdf_integrate_sec_ +=
        std::chrono::duration<double>(integrate_end - integrate_start).count();
    ++integrated;

    if (live_visualization && live_publish_stride > 0 &&
        (integrated % live_publish_stride == 0)) {
      updateMesh();
      publishPointclouds();
      publishMap(false);
    }

    if (integrated % 20 == 0) {
      double elapsed =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start)
              .count();
      ROS_INFO("[Jixian] %zu depth frames processed, speed: %.1f fps",
               integrated, integrated / std::max(1e-6, elapsed));
    }
  }

  bag.close();

  double total_time =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start)
          .count();

  ROS_INFO("========================================");
  ROS_INFO("[Jixian] Depth Build Complete! Time: %.4f seconds, Frames: %zu",
           total_time, integrated);
  ROS_INFO("========================================");

  {
    std::ofstream ofs("/tmp/voxblox_pure_time.txt");
    ofs << "pure_tsdf_integrate " << accumulated_tsdf_integrate_sec_ << std::endl;
    ofs << "wall_time " << total_time << std::endl;
    ofs << "frames " << integrated << std::endl;
    ofs.close();
  }

  bool support_saved = true;
  if (online_support) {
    support_saved = online_support->save(support_cache_path);
    ROS_INFO("[WarpVox] Bounded support: cells=%zu samples=%zu saved=%s",
             online_support->cellCount(), online_support->sampleCount(),
             support_saved ? "true" : "false");
    if (!support_saved) {
      ROS_ERROR("[WarpVox] Failed to save bounded support: %s",
                support_cache_path.c_str());
    }
  }
  bool persistent_cache_saved = true;
  if (record_persistent_kf_cache && persistent_cache_changed) {
    try {
      persistent_kf_cache.saveAtomic(persistent_kf_cache_path);
    } catch (const std::exception& e) {
      persistent_cache_saved = false;
      ROS_ERROR("[WarpVox] Failed to save persistent KF cache: %s", e.what());
    }
  }
  if (record_persistent_kf_cache) {
    ROS_INFO("[WarpVox] Persistent KF cache: appended=%zu missed=%zu total=%zu saved=%s",
             persistent_appended, persistent_missed,
             persistent_kf_cache.records.size(),
             persistent_cache_saved ? "true" : "false");
  }
  if (use_rgb) {
    const double colored_ratio = total_points > 0
        ? 100.0 * static_cast<double>(colored_points) /
              static_cast<double>(total_points)
        : 0.0;
    ROS_INFO("[WarpVox] RGB-colored depth points: %zu/%zu (%.2f%%)",
             colored_points, total_points, colored_ratio);
  }

  return integrated > 0 && support_saved && persistent_cache_saved;
}

bool TsdfServer::buildFromTrajectoryCallback(
    voxblox_msgs::FilePath::Request& request,
    voxblox_msgs::FilePath::Response& response) {

  ROS_INFO("========================================");
  ROS_INFO("[Jixian] Build TSDF from Trajectory (Smooth)");
  ROS_INFO("========================================");

  std::string trajectory_path, bag_path, topic;
  std::stringstream ss(request.file_path);
  std::string part;
  std::vector<std::string> parts;
  while (std::getline(ss, part, '|')) parts.push_back(part);

  if (parts.size() >= 1) trajectory_path = parts[0];
  if (parts.size() >= 2) bag_path = parts[1];
  if (parts.size() >= 3) topic = parts[2];

  if (bag_path.empty()) bag_path = "/home/jixian/data.bag";
  if (topic.empty()) topic = "/camera/depth/points";

  ROS_INFO("  Trajectory: %s", trajectory_path.c_str());
  ROS_INFO("  Bag: %s", bag_path.c_str());
  ROS_INFO("  Topic: %s", topic.c_str());

  ROS_INFO("[Jixian] Clearing map...");
  clear();

  std::vector<PoseStamped> trajectory;
  if (!loadTrajectoryTUM(trajectory_path, trajectory)) {
    ROS_ERROR("Failed to load trajectory!");
    return true;
  }

  // Use the interpolated build function
  bool success = buildTsdfFromBagInterp(bag_path, topic, trajectory);

  if (success) {
    ROS_INFO("[Jixian] Success! Use save_map and generate_mesh to export.");
  } else {
    ROS_WARN("[Jixian] Failed to build TSDF from bag.");
  }

  return true;
}

bool TsdfServer::buildFromTrajectoryDepthCallback(
    voxblox_msgs::FilePath::Request& request,
    voxblox_msgs::FilePath::Response& response) {

  ROS_INFO("========================================");
  ROS_INFO("[Jixian] Build TSDF from Trajectory DEPTH");
  ROS_INFO("========================================");

  std::string trajectory_path, bag_path, depth_topic, camera_info_topic;
  std::string color_topic, color_info_topic, support_cache_path;
  std::string persistent_kf_cache_path, cache_trajectory_path;
  std::stringstream ss(request.file_path);
  std::string part;
  std::vector<std::string> parts;
  while (std::getline(ss, part, '|')) parts.push_back(part);

  if (parts.size() >= 1) trajectory_path = parts[0];
  if (parts.size() >= 2) bag_path = parts[1];
  if (parts.size() >= 3) depth_topic = parts[2];
  if (parts.size() >= 4) camera_info_topic = parts[3];
  if (parts.size() >= 5) color_topic = parts[4];
  if (parts.size() >= 6) color_info_topic = parts[5];
  if (parts.size() >= 7) support_cache_path = parts[6];
  if (parts.size() >= 8) persistent_kf_cache_path = parts[7];
  if (parts.size() >= 9) cache_trajectory_path = parts[8];

  if (bag_path.empty()) bag_path = "/home/jixian/data.bag";
  if (depth_topic.empty()) depth_topic = "/camera/depth/image_rect_raw";
  if (camera_info_topic.empty()) camera_info_topic = "/camera/depth/camera_info";

  ROS_INFO("  Trajectory: %s", trajectory_path.c_str());
  ROS_INFO("  Bag: %s", bag_path.c_str());
  ROS_INFO("  Depth topic: %s", depth_topic.c_str());
  ROS_INFO("  CameraInfo topic: %s", camera_info_topic.c_str());
  if (!color_topic.empty()) ROS_INFO("  Color topic: %s", color_topic.c_str());
  if (!support_cache_path.empty()) {
    ROS_INFO("  Support cache: %s", support_cache_path.c_str());
  }
  if (!persistent_kf_cache_path.empty()) {
    ROS_INFO("  Persistent KF cache: %s", persistent_kf_cache_path.c_str());
  }

  ROS_INFO("[Jixian] Clearing map...");
  clear();

  std::vector<PoseStamped> trajectory;
  if (!loadTrajectoryTUM(trajectory_path, trajectory)) {
    ROS_ERROR("Failed to load trajectory!");
    return true;
  }
  std::vector<PoseStamped> cache_keyframes;
  if (!persistent_kf_cache_path.empty() &&
      !loadTrajectoryTUM(cache_trajectory_path, cache_keyframes)) {
    ROS_ERROR("Failed to load persistent-cache KF trajectory!");
    return true;
  }

  bool success =
      buildTsdfFromDepthBagInterp(bag_path, depth_topic, camera_info_topic,
                                  trajectory, false, 10, color_topic,
                                  color_info_topic, support_cache_path,
                                  persistent_kf_cache_path, cache_keyframes);

  if (success) {
    ROS_INFO("[Jixian] Success! Use save_map and generate_mesh to export.");
  } else {
    ROS_WARN("[Jixian] Failed to build TSDF from depth bag.");
  }

  return true;
}

bool TsdfServer::buildOnMapCallback(
    voxblox_msgs::FilePath::Request& request,
    voxblox_msgs::FilePath::Response& response) {

  ROS_INFO("========================================");
  ROS_INFO("[Jixian] Build TSDF ON EXISTING MAP (no clear)");
  ROS_INFO("========================================");

  std::string trajectory_path, bag_path, topic;
  std::stringstream ss(request.file_path);
  std::string part;
  std::vector<std::string> parts;
  while (std::getline(ss, part, '|')) parts.push_back(part);

  if (parts.size() >= 1) trajectory_path = parts[0];
  if (parts.size() >= 2) bag_path        = parts[1];
  if (parts.size() >= 3) topic           = parts[2];

  if (bag_path.empty()) bag_path = "/home/jixian/data.bag";
  if (topic.empty())    topic    = "/camera/depth/points";

  ROS_INFO("  Trajectory: %s", trajectory_path.c_str());
  ROS_INFO("  Bag:        %s", bag_path.c_str());
  ROS_INFO("  Topic:      %s", topic.c_str());
  ROS_INFO("[Jixian] Keeping existing map (NO clear).");
  ROS_INFO("[Jixian] Current blocks: %zu",
           tsdf_map_->getTsdfLayer().getNumberOfAllocatedBlocks());

  std::vector<PoseStamped> trajectory;
  if (!loadTrajectoryTUM(trajectory_path, trajectory)) {
    ROS_ERROR("[Jixian] Failed to load trajectory!");
    return true;
  }

  bool success = buildTsdfFromBagInterp(bag_path, topic, trajectory);

  if (success) {
    ROS_INFO("[Jixian] Build-on-map complete!");
    ROS_INFO("[Jixian] Total blocks now: %zu",
             tsdf_map_->getTsdfLayer().getNumberOfAllocatedBlocks());
    ROS_INFO("[Jixian] Use save_map and generate_mesh to export.");
  } else {
    ROS_WARN("[Jixian] buildOnMap failed.");
  }

  return true;
}

bool TsdfServer::buildOnMapDepthVideoCallback(
    voxblox_msgs::FilePath::Request& request,
    voxblox_msgs::FilePath::Response& response) {

  ROS_INFO("========================================");
  ROS_INFO("[Jixian] Build DEPTH ON EXISTING MAP (video mode, no clear)");
  ROS_INFO("========================================");

  std::string trajectory_path, bag_path, depth_topic, camera_info_topic;
  std::string color_topic, color_info_topic, support_cache_path;
  std::string persistent_kf_cache_path, cache_trajectory_path;
  std::stringstream ss(request.file_path);
  std::string part;
  std::vector<std::string> parts;
  while (std::getline(ss, part, '|')) parts.push_back(part);

  if (parts.size() >= 1) trajectory_path = parts[0];
  if (parts.size() >= 2) bag_path = parts[1];
  if (parts.size() >= 3) depth_topic = parts[2];
  if (parts.size() >= 4) camera_info_topic = parts[3];
  if (parts.size() >= 5) color_topic = parts[4];
  if (parts.size() >= 6) color_info_topic = parts[5];
  if (parts.size() >= 7) support_cache_path = parts[6];
  if (parts.size() >= 8) persistent_kf_cache_path = parts[7];
  if (parts.size() >= 9) cache_trajectory_path = parts[8];

  if (bag_path.empty()) bag_path = "/home/jixian/data.bag";
  if (depth_topic.empty()) depth_topic = "/camera/depth/image_rect_raw";
  if (camera_info_topic.empty()) camera_info_topic = "/camera/depth/camera_info";

  ROS_INFO("  Trajectory: %s", trajectory_path.c_str());
  ROS_INFO("  Bag: %s", bag_path.c_str());
  ROS_INFO("  Depth topic: %s", depth_topic.c_str());
  ROS_INFO("  CameraInfo topic: %s", camera_info_topic.c_str());
  if (!color_topic.empty()) ROS_INFO("  Color topic: %s", color_topic.c_str());
  if (!support_cache_path.empty()) {
    ROS_INFO("  Support cache: %s", support_cache_path.c_str());
  }
  if (!persistent_kf_cache_path.empty()) {
    ROS_INFO("  Persistent KF cache: %s", persistent_kf_cache_path.c_str());
  }
  ROS_INFO("[Jixian] Keeping existing map (NO clear). Current blocks: %zu",
           tsdf_map_->getTsdfLayer().getNumberOfAllocatedBlocks());

  std::vector<PoseStamped> trajectory;
  if (!loadTrajectoryTUM(trajectory_path, trajectory)) {
    ROS_ERROR("[Jixian] Failed to load trajectory!");
    return true;
  }
  std::vector<PoseStamped> cache_keyframes;
  if (!persistent_kf_cache_path.empty() &&
      !loadTrajectoryTUM(cache_trajectory_path, cache_keyframes)) {
    ROS_ERROR("[Jixian] Failed to load persistent-cache KF trajectory!");
    return true;
  }

  // Temporarily force live pointcloud publishing during integration.
  const bool prev_publish_on_update = publish_pointclouds_on_update_;
  publish_pointclouds_on_update_ = true;

  bool success = buildTsdfFromDepthBagInterp(
      bag_path, depth_topic, camera_info_topic, trajectory, true, 8,
      color_topic, color_info_topic, support_cache_path,
      persistent_kf_cache_path, cache_keyframes);

  publish_pointclouds_on_update_ = prev_publish_on_update;

  // Final refresh to keep visualization stable after service returns.
  updateMesh();
  publishPointclouds();
  publishMap(false);

  if (success) {
    ROS_INFO("[Jixian] build_on_map_depth_video complete. Total blocks now: %zu",
             tsdf_map_->getTsdfLayer().getNumberOfAllocatedBlocks());
  } else {
    ROS_WARN("[Jixian] build_on_map_depth_video failed.");
  }
  return true;
}



}  // namespace voxblox
