#include "go1_navigation/live_core.hpp"
#include "go1_navigation/capture_sync.hpp"
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/bool.hpp>
#include <tf2/buffer_core.h>
#include <tf2_msgs/msg/tf_message.hpp>
#include <tf2/LinearMath/Transform.h>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <cstring>
#include <sstream>
#include <iostream>
#include <chrono>
using namespace std::chrono_literals;
using go1_live::Pose;using go1_live::Point;using go1_live::Velocity;
static double mono(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static std::string escape_json(const std::string& value){
 std::string out;for(unsigned char c:value){if(c=='"'||c=='\\')out+='\\';if(c<32)out+=' ';else out+=char(c);}return out;
}
static double stamp(const builtin_interfaces::msg::Time&s){return s.sec+s.nanosec*1e-9;}
class LiveWorld:public rclcpp::Node {
 public:
 LiveWorld():Node("live_world"){
  raw_=declare_parameter<std::string>("raw_cloud","/zed/zed_node/point_cloud/cloud_registered");
  depth_age_=declare_parameter("depth_max_age",.50);odom_age_=declare_parameter("odom_max_age",.30);
  length_=declare_parameter("half_length",.44);width_=declare_parameter("half_width",.34);
  speed_=declare_parameter("speed",.60);side_=declare_parameter("side_speed",.30);reverse_=declare_parameter("reverse_speed",.30);yaw_=declare_parameter("yaw_speed",.90);
  world_.range=declare_parameter("range",3.);world_.height=declare_parameter("obstacle_height",.10);
  world_.history=declare_parameter("history",3.);world_.forward_history=declare_parameter("forward_history",.30);
  stride_=declare_parameter("cloud_stride",3);
  if(depth_age_<=0||depth_age_>.65||odom_age_<=0||odom_age_>.30||length_<.4||width_<.3||stride_<1||stride_>6||speed_>.6||side_>.3||reverse_>.3||yaw_>.9)throw std::runtime_error("Invalid V5 safety/configuration limits");
  auto durable=rclcpp::QoS(1).reliable().transient_local();
  // Only /tf_static enters this buffer. Capture transforms never wait for or
  // interpolate the independently transported dynamic world->camera TF.
  static_sub_=create_subscription<tf2_msgs::msg::TFMessage>("/tf_static",rclcpp::QoS(100).reliable().transient_local(),[this](tf2_msgs::msg::TFMessage::SharedPtr m){
   for(const auto& t:m->transforms)rigid_buffer_.setTransform(t,"camera_rigid_tf",true);
  });
  camera_sub_=create_subscription<nav_msgs::msg::Odometry>("accepted_camera_pose",rclcpp::SensorDataQoS().keep_last(60),[this](nav_msgs::msg::Odometry::SharedPtr m){
   auto&p=m->pose.pose.position;auto&q=m->pose.pose.orientation;
   if(m->header.frame_id!="go1_odom"||m->child_frame_id!="zed_camera_link"){fail("ACCEPTED_CAMERA_POSE_FRAME_MISMATCH");return;}
   const int64_t key=int64_t(m->header.stamp.sec)*1000000000LL+m->header.stamp.nanosec;
   tf2::Quaternion rotation(q.x,q.y,q.z,q.w);
   if(key<=0||!std::isfinite(p.x+p.y+p.z+q.x+q.y+q.z+q.w)||std::abs(rotation.length2()-1.)>.001){fail("INVALID_ACCEPTED_CAMERA_POSE");return;}
   std::lock_guard<std::mutex> g(mutex_);camera_poses_.add(key,tf2::Transform(rotation,tf2::Vector3(p.x,p.y,p.z)));cv_.notify_one();
  });
  map_pub_=create_publisher<nav_msgs::msg::OccupancyGrid>("world_map",durable);
  status_pub_=create_publisher<std_msgs::msg::String>("map_guard_status",1);
  checked_pub_=create_publisher<geometry_msgs::msg::Twist>("cmd_vel_checked",1);
  prior_sub_=create_subscription<nav_msgs::msg::OccupancyGrid>("boundary_map",durable,[this](nav_msgs::msg::OccupancyGrid::SharedPtr m){
   auto&o=m->info.origin.orientation;auto&v=m->info.origin.position;
   if(m->header.frame_id!="go1_odom"||!std::isfinite(o.x+o.y+o.z+o.w+v.x+v.y+v.z)||std::abs(o.x)+std::abs(o.y)+std::abs(o.z)+std::abs(o.w-1)>1e-6||std::abs(v.z)>1e-6){fail("PRIOR_FRAME_OR_ROTATION");return;}
   std::lock_guard<std::mutex> g(mutex_);prior_=m;cv_.notify_one();
  });
  cloud_sub_=create_subscription<sensor_msgs::msg::PointCloud2>(raw_,rclcpp::SensorDataQoS().keep_last(1),[this](sensor_msgs::msg::PointCloud2::SharedPtr m){
   std::lock_guard<std::mutex> g(mutex_);
   captures_.push(int64_t(m->header.stamp.sec)*1000000000LL+m->header.stamp.nanosec,m,camera_poses_);
   superseded_=captures_.superseded;unapproved_=captures_.unapproved;received_++;cv_.notify_one();
  });
  odom_sub_=create_subscription<nav_msgs::msg::Odometry>("odom",rclcpp::SensorDataQoS().keep_last(20),[this](nav_msgs::msg::Odometry::SharedPtr m){
   auto&p=m->pose.pose.position;auto&q=m->pose.pose.orientation;auto&v=m->twist.twist;
   if(m->header.frame_id!="go1_odom"||m->child_frame_id!="go1_base_footprint"){fail("ODOM_FRAME_MISMATCH");return;}
   double a=atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z));
   if(!std::isfinite(p.x+p.y+a+v.linear.x+v.linear.y+v.angular.z)||std::abs(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w-1.)>.02){fail("INVALID_ODOM");return;}
   std::lock_guard<std::mutex> g(mutex_);if(stamp(m->header.stamp)<=pose_stamp_)return;pose_={p.x,p.y,a};measured_={v.linear.x,v.linear.y,v.angular.z};pose_stamp_=stamp(m->header.stamp);
  });
  cmd_sub_=create_subscription<geometry_msgs::msg::TwistStamped>("cmd_vel_profiled",1,[this](geometry_msgs::msg::TwistStamped::SharedPtr m){
   auto&v=m->twist.linear;auto&w=m->twist.angular;
   if(m->header.frame_id!="base_link"){fail("PROFILED_COMMAND_FRAME_MISMATCH");return;}
   if(!std::isfinite(v.x+v.y+v.z+w.x+w.y+w.z)||v.x<-.3001||v.x>.6001||std::abs(v.y)>.3001||std::abs(w.z)>.9001||std::abs(v.z)+std::abs(w.x)+std::abs(w.y)>1e-6){fail("INVALID_SMOOTHED_COMMAND");return;}
   const double age=now().seconds()-stamp(m->header.stamp);
   const int64_t key=int64_t(m->header.stamp.sec)*1000000000LL+m->header.stamp.nanosec;
   if(age<-.02||age>.20)return;
   std::lock_guard<std::mutex> g(mutex_);if(key<=command_stamp_ns_)return;
   command_stamp_ns_=key;command_={v.x,v.y,w.z};command_time_=mono()-std::max(0.,age);
  });
  permit_sub_=create_subscription<std_msgs::msg::Bool>("mission_permit",1,[this](std_msgs::msg::Bool::SharedPtr m){permit_=m->data;permit_time_=mono();});
  // Timer never does cloud decoding, TF waits, or ROS service/action calls.
  timer_=create_wall_timer(20ms,[this]{guard();});worker_=std::thread([this]{work();});
 }
 ~LiveWorld(){running_=false;cv_.notify_all();if(worker_.joinable())worker_.join();}
 private:
 void fail(const std::string& reason){std::lock_guard<std::mutex> g(fault_mutex_);if(fatal_.empty())fatal_=reason;}
 std::string fault(){std::lock_guard<std::mutex> g(fault_mutex_);return fatal_;}
 void work(){
  while(running_){
   sensor_msgs::msg::PointCloud2::SharedPtr cloud;nav_msgs::msg::OccupancyGrid::SharedPtr prior;Pose pose;Velocity intent;
   tf2::Transform camera;
   {std::unique_lock<std::mutex> g(mutex_);cv_.wait_for(g,10ms,[this]{return !running_||(captures_.size()&&prior_);});
    if(!running_)break;if(!prior_)continue;
    cloud=captures_.take(now().nanoseconds(),int64_t(depth_age_*1e9),last_used_ns_,camera_poses_,camera);
    superseded_=captures_.superseded;unapproved_=captures_.unapproved;
    if(!cloud&&captures_.size())approval_waits_++;
    prior=prior_;pose=pose_;intent=command_;}
   if(!cloud){std::this_thread::sleep_for(5ms);continue;}
   last_used_ns_=int64_t(cloud->header.stamp.sec)*1000000000LL+cloud->header.stamp.nanosec;
   double t=stamp(cloud->header.stamp),age=now().seconds()-t,start=mono();
   geometry_msgs::msg::TransformStamped rigid;
   // This BufferCore contains static transforms only. Its three-argument
   // lookup is immediate: no timeout overload, dedicated TF thread or polling.
   // TimePointZero applies ONLY to this fixed mounting transform. The moving
   // world->camera pose above still requires this cloud's exact accepted stamp.
   try{rigid=rigid_buffer_.lookupTransform("zed_camera_link",cloud->header.frame_id,tf2::TimePointZero);}
   catch(const tf2::TransformException&e){tf_wait_++;{std::lock_guard<std::mutex> g(mutex_);tf_error_=e.what();cloud_frame_=cloud->header.frame_id;}continue;}
   try{
    if(cloud->is_bigendian)throw std::runtime_error("BIG_ENDIAN_CLOUD_UNSUPPORTED");
    int offsets[3]={-1,-1,-1};for(const auto&f:cloud->fields)for(int i=0;i<3;i++)if(f.name==std::string(1,"xyz"[i])&&f.datatype==7&&f.count==1)offsets[i]=int(f.offset);
    for(int o:offsets)if(o<0||size_t(o+4)>cloud->point_step)throw std::runtime_error("INVALID_XYZ_LAYOUT");
    if(cloud->height<1||cloud->width<1||cloud->row_step<uint64_t(cloud->width)*cloud->point_step||cloud->data.size()<uint64_t(cloud->row_step)*cloud->height)throw std::runtime_error("INVALID_CLOUD_LENGTH");
    auto&q=rigid.transform.rotation;auto&v=rigid.transform.translation;
    tf2::Quaternion quat(q.x,q.y,q.z,q.w);if(!std::isfinite(q.x+q.y+q.z+q.w+v.x+v.y+v.z)||std::abs(quat.length2()-1)>.001)throw std::runtime_error("INVALID_CAPTURE_TRANSFORM");
    tf2::Transform tf=camera*tf2::Transform(quat,tf2::Vector3(v.x,v.y,v.z));
    const auto origin=tf.getOrigin();
    std::vector<Point> points;points.reserve(16000);
    // Keep organized row_step; invalid/masked pixels never become clearing rays.
    int step=stride_;while((cloud->width+step-1)/step*((cloud->height+step-1)/step)>18000)step++;
    for(unsigned y=0;y<cloud->height;y+=step)for(unsigned x=0;x<cloud->width;x+=step){
     const auto*data=cloud->data.data()+size_t(y)*cloud->row_step+size_t(x)*cloud->point_step;float f[3];
     for(int i=0;i<3;i++)std::memcpy(&f[i],data+offsets[i],4);
     if(!std::isfinite(f[0])||!std::isfinite(f[1])||!std::isfinite(f[2]))continue;
     double distance=std::sqrt(f[0]*f[0]+f[1]*f[1]+f[2]*f[2]);if(distance<.25||distance>6.2)continue;
     auto p=tf*tf2::Vector3(f[0],f[1],f[2]);points.push_back({p.x(),p.y(),p.z()});
    }
    if(points.size()<100){invalid_++;continue;}
    world_.setup(prior->info.width,prior->info.height,prior->info.resolution,prior->info.origin.position.x,prior->info.origin.position.y,prior->data);
    bool maneuver=intent.x<-.02||std::abs(intent.y)>.02||std::abs(intent.w)>.12;
    if(!world_.update(t,{origin.x(),origin.y(),origin.z()},points,pose,maneuver))throw std::runtime_error("INVALID_CAPTURE_UPDATE");
    auto grid=world_.planning_map();auto safety=world_.map(world_.forward_history);auto history=world_.map(world_.history);double end=mono();
    // Do not make an expired result fresh merely by publishing it now.
    if(now().seconds()-t>depth_age_){expired_++;continue;}
    auto msg=*prior;msg.header.stamp=cloud->header.stamp;msg.data=grid;
    {std::lock_guard<std::mutex> g(mutex_);tf_error_.clear();cloud_frame_=cloud->header.frame_id;input_age_=age;snapshot_=world_;snapshot_.occupied.clear();grid_=std::move(safety);history_grid_=std::move(history);capture_=t;processing_ms_=(end-start)*1000;valid_=points.size();maneuver_=maneuver;}
    map_pub_->publish(msg);processed_++;
   }catch(const std::exception&e){fail(e.what());}
  }
 }
 void guard(){
  const auto fatal=fault();
  const double current=mono(),ros=now().seconds();go1_live::World geometry;std::vector<int8_t> grid;Pose p;Velocity v,m;
  double capture,odom,command_time,processing,input_age,camera_age;size_t valid,queued;uint64_t queue_expired;bool maneuver,used_history;std::string tf_error,cloud_frame;
  {std::unique_lock<std::mutex> g(mutex_,std::try_to_lock);if(!g.owns_lock())return;
   camera_age=camera_poses_.latest()?ros-camera_poses_.latest()*1e-9:-1.;queued=captures_.size();queue_expired=captures_.expired;
   tf_error=tf_error_;cloud_frame=cloud_frame_;input_age=input_age_;geometry=snapshot_;p=pose_;v=command_;m=measured_;
   used_history=v.x<-.02||std::abs(v.y)>.02||std::abs(v.w)>.12||m.x<-.02||std::abs(m.y)>.02||std::abs(m.w)>.12;grid=used_history?history_grid_:grid_;capture=capture_;odom=pose_stamp_;command_time=command_time_;processing=processing_ms_;valid=valid_;maneuver=maneuver_;}
  go1_live::Collision collision;std::string collision_phase;double extra=0.;
  double age=ros-capture,oa=ros-odom;std::string sensor="READY",reason="CLEAR";bool sensor_ok=true;
  if(grid.empty()){sensor="WAITING_FIRST_WORLD_MAP";sensor_ok=false;}
  else if(age<-.02||age>depth_age_){sensor="DEPTH_STALE";sensor_ok=false;}
  else if(oa<-.02||oa>odom_age_){sensor="ODOM_STALE";sensor_ok=false;}
  if(!fatal.empty()){sensor=fatal;sensor_ok=false;}
  bool active=permit_&&current-permit_time_<.20;double scale=1.;Velocity output{};
  if(!sensor_ok)reason=sensor;
  else if(!active)reason="MISSION_IDLE";
  else if(current-command_time>.20)reason="WAITING_CONTROLLER_COMMAND";
  else {
   // Use the observed pose, predict over its bounded delivery age, and cover
   // uncertainty in that short prediction with an additional footprint margin.
   p=go1_live::advance(p,m,std::max(0.,oa));
   extra=.025+std::min(.12,std::hypot(m.x,m.y)*std::max(0.,oa));
   double norm=std::hypot(v.x,v.y);scale=norm>speed_?speed_/norm:1.;
   if(v.x>speed_)scale=std::min(scale,speed_/v.x);if(v.x< -reverse_)scale=std::min(scale,reverse_/-v.x);
   if(std::abs(v.y)>side_)scale=std::min(scale,side_/std::abs(v.y));if(std::abs(v.w)>yaw_)scale=std::min(scale,yaw_/std::abs(v.w));
   // Slow as depth delivery gets late. A sustained outage stops, then resumes
   // after two advancing captures; it never cancels the mission.
   if(age>.22)scale=std::min(scale,std::clamp((depth_age_-age)/(depth_age_-.22),0.,1.));
   if(!previous_sensor_ok_){recovery_capture_=capture;recovering_=true;}
   if(recovering_&&capture<=recovery_capture_)reason="WAITING_FRESH_CAPTURE";
   else {
    recovering_=false;
    if(!go1_live::swept_clear(geometry,grid,p,m,length_+extra,width_+extra,std::max(.10,age),&collision)){
     reason="BRAKING_ENVELOPE_BLOCKED";collision_phase="MEASURED_BRAKING";
    }
    else {
     for(int attempt=0;attempt<5;attempt++){
      Velocity candidate{v.x*scale,v.y*scale,v.w*scale};
      go1_live::Collision trial;
      if(go1_live::swept_clear(geometry,grid,p,candidate,length_+extra,width_+extra,std::max(.10,age),&trial)){output=candidate;break;}
      collision=trial;collision_phase="COMMANDED_SWEEP";
      scale*=.5;reason="PATH_BLOCKED";
     }
     if(std::abs(output.x)+std::abs(output.y)+std::abs(output.w)>1e-5)reason=scale<.99?"CLEAR_REDUCED":"CLEAR";
    }
   }
  }
  previous_sensor_ok_=sensor_ok;
  geometry_msgs::msg::Twist cmd;cmd.linear.x=output.x;cmd.linear.y=output.y;cmd.angular.z=output.w;checked_pub_->publish(cmd);
  if(current-last_status_>.09||(!sensor_ok&&reason!=last_reason_)){
   std::ostringstream s;s.precision(17);s<<"{\"ok\":"<<(sensor_ok?"true":"false")<<",\"sensor_ok\":"<<(sensor_ok?"true":"false")<<",\"sensor_reason\":\""<<escape_json(sensor)<<"\",\"reason\":\""<<escape_json(reason)<<"\",\"cloud_age_s\":"<<(capture>0?age:-1)<<",\"odom_age_s\":"<<(odom>0?oa:-1)<<",\"processing_ms\":"<<processing<<",\"valid_depth_points\":"<<valid<<",\"received\":"<<received_<<",\"processed\":"<<processed_<<",\"superseded\":"<<superseded_<<",\"expired\":"<<(expired_+queue_expired)<<",\"tf_waits\":"<<tf_wait_<<",\"invalid_frames\":"<<invalid_<<",\"unapproved_captures\":"<<unapproved_<<",\"capture_approval_waits\":"<<approval_waits_<<",\"maneuver_history\":"<<(maneuver?"true":"false")<<",\"scale\":"<<scale<<",\"map_capture_s\":"<<capture<<",\"checked\":["<<output.x<<","<<output.y<<","<<output.w<<"],\"fatal\":";
   if(fatal.empty())s<<"null";else s<<"\""<<escape_json(fatal)<<"\"";
   s<<",\"command_pipeline\":\"PROFILE_BEFORE_GUARD_V1\",\"guard_uses_history\":"<<(used_history?"true":"false")
    <<",\"planning_history_s\":"<<world_.history
    <<",\"guard_pose\":["<<p.x<<","<<p.y<<","<<p.yaw<<"],\"profiled\":["<<v.x<<","<<v.y<<","<<v.w
    <<"],\"measured\":["<<m.x<<","<<m.y<<","<<m.w<<"],\"command_age_s\":"<<current-command_time<<",\"collision\":";
   if(collision_phase.empty())s<<"null";
   else{s<<"{\"phase\":\""<<collision_phase<<"\",\"kind\":\""<<collision.kind<<"\",\"cell\":"<<collision.cell
    <<",\"cell_xy\":";if(collision.cell<0)s<<"null";else s<<"["<<collision.point.x<<","<<collision.point.y<<"]";
    s<<",\"cost\":"<<collision.cost<<",\"sweep_time_s\":"<<collision.at_s
     <<",\"footprint_pose\":["<<collision.pose.x<<","<<collision.pose.y<<","<<collision.pose.yaw
     <<"],\"half_length\":"<<length_+extra<<",\"half_width\":"<<width_+extra<<"}";}
   s<<",\"source_frame\":\""<<escape_json(cloud_frame)<<"\",\"target_frame\":\"go1_odom\",\"last_tf_error\":\""<<escape_json(tf_error)<<"\",\"input_age_s\":"<<input_age<<",\"pose_handoff\":\"ACCEPTED_CAMERA_POSE_V1\",\"rigid_tf_lookup\":\"BUFFER_CORE_STATIC_V1\",\"accepted_pose_age_s\":"<<camera_age<<",\"capture_queue_size\":"<<queued<<"}";
   std_msgs::msg::String msg;msg.data=s.str();status_pub_->publish(msg);last_status_=current;
   if(reason!=last_reason_){if(current-last_log_>1.||!sensor_ok){RCLCPP_INFO(get_logger(),"%s",s.str().c_str());last_log_=current;}last_reason_=reason;}
  }
 }
 tf2::BufferCore rigid_buffer_;
 rclcpp::Subscription<tf2_msgs::msg::TFMessage>::SharedPtr static_sub_;
 rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr camera_sub_;
 std::mutex mutex_,fault_mutex_;std::condition_variable cv_;std::thread worker_;std::atomic<bool> running_{true};
 go1_live::World world_,snapshot_;std::vector<int8_t>grid_,history_grid_;
 nav_msgs::msg::OccupancyGrid::SharedPtr prior_;
 go1_capture::AcceptedPoses<tf2::Transform> camera_poses_;
 go1_capture::CaptureQueue<sensor_msgs::msg::PointCloud2::SharedPtr> captures_;
 int64_t last_used_ns_=0;
 Pose pose_;Velocity measured_,command_;double pose_stamp_=-1e9,capture_=-1e9,command_time_=-1e9,processing_ms_=0,last_status_=-1e9,last_log_=-1e9;
 double depth_age_,odom_age_,length_,width_,speed_,side_,reverse_,yaw_,recovery_capture_=-1e9;
 bool permit_=false,maneuver_=false,previous_sensor_ok_=false,recovering_=false;double permit_time_=-1e9;size_t valid_=0;int stride_;
 double input_age_=-1.;std::string raw_,fatal_,last_reason_,tf_error_,cloud_frame_;std::atomic<uint64_t>received_{0},processed_{0},superseded_{0},expired_{0},tf_wait_{0},invalid_{0},unapproved_{0},approval_waits_{0};
 rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
 rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr prior_sub_;
 rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  int64_t command_stamp_ns_=0;
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_sub_;
 rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr permit_sub_;
 rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr map_pub_;
 rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr checked_pub_;
 rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;rclcpp::TimerBase::SharedPtr timer_;
};
int main(int argc,char**argv){rclcpp::init(argc,argv);try{rclcpp::spin(std::make_shared<LiveWorld>());}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;rclcpp::shutdown();return 1;}rclcpp::shutdown();return 0;}
