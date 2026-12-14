// Go1 high-level commissioning transport. Uses the user's installed Unitree SDK.
// Its UDP thread overwrites movement fields and enforces monotonic deadlines on
// EVERY send; SDK metadata is initialized once, as in the visitor transport.
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <sstream>
#include <thread>
#include <stdexcept>
#include <fcntl.h>
#include <unistd.h>
#include <sys/file.h>
#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <std_msgs/msg/string.hpp>
#include <unitree_legged_sdk/udp.h>
#include "go1_navigation/command_deadline.hpp"
#include "go1_navigation/posture_gate.hpp"
#include "go1_navigation/startup_sequence.hpp"
#include "go1_navigation/command_receiver.hpp"
#include "go1_navigation/shutdown_sequence.hpp"
#include "go1_navigation/telemetry_recovery.hpp"
using Clock=std::chrono::steady_clock;
using namespace std::chrono_literals;
static double steady(){return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();}
static constexpr const char* BUILD_ID="GO1_NAV5_OMNI_DRIVER_1";
static void json_number(std::ostream& stream,double value){if(std::isfinite(value))stream<<value;else stream<<"null";}
class Driver : public rclcpp::Node {
 public:
  Driver():Node("go1_driver") {
    if(!declare_parameter<bool>("enable_motors",false))throw std::runtime_error("Motor launch requires enable_motors:=true");
    already_standing_=declare_parameter<bool>("start_already_standing",true);
    sit_on_shutdown_=declare_parameter<bool>("sit_on_shutdown",true);
    startup_=go1_nav::StartupSequence(already_standing_);
    lock_=::open("/tmp/go1_nav_v2_driver.lock",O_CREAT|O_RDWR,0600);
    if(lock_<0||flock(lock_,LOCK_EX|LOCK_NB)<0)throw std::runtime_error("Another Go1 navigation driver owns the robot (shared v2/v3 lock)");
    auto ip=declare_parameter<std::string>("robot_ip","192.168.123.161");
    udp_=std::make_unique<UNITREE_LEGGED_SDK::UDP>(8090,ip.c_str(),8082,sizeof(UNITREE_LEGGED_SDK::HighCmd),sizeof(UNITREE_LEGGED_SDK::HighState),false,UNITREE_LEGGED_SDK::RecvEnum::nonBlock);
    pub_=create_publisher<std_msgs::msg::String>("driver_status",1);
    sub_=create_subscription<geometry_msgs::msg::TwistStamped>("motor_command",rclcpp::SensorDataQoS().keep_last(1),[this](geometry_msgs::msg::TwistStamped::ConstSharedPtr m){
      const auto& t=m->twist;
      // Compute from numeric ROS timestamps; invalid stamps cannot throw out
      // of the callback or be mistaken for a velocity-content fault.
      const int64_t stamp=int64_t(m->header.stamp.sec)*1000000000LL+m->header.stamp.nanosec;
      const double age=now().seconds()-double(stamp)*1e-9;
      std::string receive_error,drop_warning;
      {
      std::lock_guard<std::mutex> g(mutex_);
      const auto previous_drops=receiver_.dropped;
      receiver_.receive(m->header.frame_id=="base_link",t.linear.x,t.linear.y,t.linear.z,t.angular.x,t.angular.y,t.angular.z,age,stamp,steady());
      command_=receiver_.command;
      if(!receiver_.fault.empty()&&fault_.empty()){
        fault_=receiver_.fault;
        receive_error=fault_;
      }else if(receiver_.dropped>previous_drops&&steady()-last_drop_log_>2.){
        last_drop_log_=steady();
        drop_warning=receiver_.last_drop;
      }
      }
      if(!receive_error.empty())RCLCPP_ERROR(get_logger(),"%s frame='%s' age=%.6f",receive_error.c_str(),m->header.frame_id.c_str(),age);
      if(!drop_warning.empty())RCLCPP_WARN(get_logger(),"%s age=%.6f; velocity cleared",drop_warning.c_str(),age);
    });
    timer_=create_wall_timer(50ms,[this]{
      std::string payload,diagnostic,motion,fault_event;
      {
      std::lock_guard<std::mutex> g(mutex_);executor_=steady();
      bool fresh=executor_-state_time_<.25;
      bool ready=phase_==3&&fresh&&telemetry_.allowed&&posture_.ready&&fault_.empty();
      const auto reason=!telemetry_.allowed&&phase_==3?telemetry_.reason:(phase_<3?startup_.reason:posture_.reason);
      std::ostringstream s;s<<"{\"build_id\":\""<<BUILD_ID<<"\",\"posture_ready\":"<<(ready?"true":"false")<<",\"mode\":"<<mode_<<",\"battery\":"<<battery_<<",\"phase\":"<<phase_<<",\"state_age_s\":"<<executor_-state_time_<<",\"fault\":\""<<fault_<<"\",\"readiness_reason\":\""<<reason<<"\",\"walk_mode_confirmed\":"<<(mode_==2?"true":"false")<<",\"vx_sent\":"<<sent_v_<<",\"vy_sent\":"<<sent_y_<<",\"wz_sent\":"<<sent_w_
        <<",\"startup_cmd_mode\":"<<startup_.command_mode()<<",\"cmd_mode_sent\":"<<sent_mode_<<",\"body_stationary\":"<<(body_stationary_?"true":"false")<<",\"fault_feedback_mode\":"<<fault_mode_<<",\"fault_command_mode\":"<<fault_command_mode_<<",\"send_count\":"<<send_count_<<",\"send_errors\":"<<send_errors_<<",\"feedback_level_flag\":"<<feedback_level_flag_<<",\"command_level_flag\":"<<command_level_flag_
        <<",\"command_status\":\""<<receiver_.status<<"\",\"accepted_commands\":"<<receiver_.accepted<<",\"dropped_commands\":"<<receiver_.dropped<<",\"last_drop_reason\":\""<<receiver_.last_drop<<"\",\"command_age_s\":";
      json_number(s,receiver_.last_age);s<<",\"last_drop_age_s\":";json_number(s,receiver_.last_drop_age);
      s<<",\"start_already_standing\":"<<(already_standing_?"true":"false")
       <<",\"sit_on_shutdown\":"<<(sit_on_shutdown_?"true":"false")
       <<",\"requested_vx\":"<<requested_v_<<",\"requested_wz\":"<<requested_w_
       <<",\"telemetry_reason\":\""<<telemetry_.reason<<"\",\"telemetry_episodes\":"<<telemetry_.episodes
       <<",\"telemetry_recovered\":"<<telemetry_.recovered<<",\"recv_count\":"<<recv_count_
       <<",\"recv_crc_errors\":"<<recv_crc_errors_<<",\"recv_flag_errors\":"<<recv_flag_errors_
       <<",\"max_receive_gap_s\":"<<max_receive_gap_<<",\"max_sdk_loop_gap_s\":"<<max_loop_gap_
       <<",\"fault_snapshot\":"<<(fault_snapshot_.empty()?"null":fault_snapshot_)<<"}";
      payload=s.str();
      if(!fault_snapshot_.empty()&&!fault_logged_){fault_event=fault_snapshot_;fault_logged_=true;}
      if(!ready&&executor_-last_diagnostic_>2.){
        last_diagnostic_=executor_;
        std::ostringstream d;d<<"STARTUP phase="<<phase_<<" sent="<<sent_mode_<<" feedback="<<mode_
          <<" fault="<<fault_<<" reason="<<reason;diagnostic=d.str();
      }
      if((std::abs(requested_v_)>1e-6||std::abs(requested_y_)>1e-6||std::abs(requested_w_)>1e-6)&&executor_-last_motion_diagnostic_>1.){
        last_motion_diagnostic_=executor_;
        std::ostringstream m;m<<"MOTION requested=("<<requested_v_<<","<<requested_y_<<","<<requested_w_
          <<") sent=("<<sent_v_<<","<<sent_y_<<","<<sent_w_<<") command_mode="<<sent_mode_
          <<" feedback_mode="<<mode_<<" posture="<<reason;motion=m.str();
      }
      }
      std_msgs::msg::String out;out.data=payload;pub_->publish(out);
      if(!fault_event.empty())RCLCPP_ERROR(get_logger(),"DRIVER_FAULT_SNAPSHOT %s",fault_event.c_str());
      if(!diagnostic.empty())RCLCPP_INFO(get_logger(),"%s",diagnostic.c_str());
      if(!motion.empty())RCLCPP_INFO(get_logger(),"%s",motion.c_str());
    });
    executor_=steady();thread_=std::thread([this]{run();});
    RCLCPP_WARN(get_logger(),"%s: start_already_standing=%d, sit_on_shutdown=%d. Zero velocity while settling; fresh guarded goal required for movement. Ctrl+C requests zero then stand-down.",BUILD_ID,int(already_standing_),int(sit_on_shutdown_));
  }
  ~Driver() override {
    stop_=true;if(thread_.joinable())thread_.join();
    try { shutdown_robot(); }
    catch(const std::exception& e){std::fprintf(stderr,"GO1_SHUTDOWN_ERROR: %s\n",e.what());}
    catch(...){std::fprintf(stderr,"GO1_SHUTDOWN_ERROR: unknown exception\n");}
    if(lock_>=0){flock(lock_,LOCK_UN);::close(lock_);}
  }
 private:
  void update_state(const UNITREE_LEGGED_SDK::HighState& s,double t){
    state_time_=t;mode_=s.mode;battery_=s.bms.SOC;feedback_level_flag_=s.levelFlag;
    physical_ok_=true;double qn=0;for(float q:s.imu.quaternion)qn+=q*q;
    if(!std::isfinite(qn)||std::abs(qn-1.)>.1){if(fault_.empty())fault_="INVALID_BODY_IMU";physical_ok_=false;}
    for(float x:s.imu.rpy)if(!std::isfinite(x)){if(fault_.empty())fault_="INVALID_BODY_IMU";physical_ok_=false;}
    for(float x:s.imu.gyroscope)if(!std::isfinite(x)){if(fault_.empty())fault_="INVALID_BODY_IMU";physical_ok_=false;}
    if(std::abs(s.imu.rpy[0])>.45||std::abs(s.imu.rpy[1])>.45){if(fault_.empty())fault_="EXCESSIVE_BODY_TILT";physical_ok_=false;}
    if(battery_<25||battery_>100)if(fault_.empty())fault_="BATTERY_OUTSIDE_TEST_RANGE";
    body_stationary_=std::isfinite(s.velocity[0])&&std::isfinite(s.velocity[1])&&std::hypot(s.velocity[0],s.velocity[1])<.04;
    for(float x:s.imu.gyroscope)body_stationary_=body_stationary_&&std::isfinite(x)&&std::abs(x)<.12;
  }
  void shutdown_robot(){
    if(!udp_)return;
    go1_nav::ShutdownSequence sequence(sit_on_shutdown_&&startup_.stand_acknowledged);
    auto previous=udp_->udpState;
    std::string last_reason;const double begin=steady();
    // No ROS publishers, callback execution or nav health is needed here.
    // The SDK remains alive, and every packet has zero linear/angular speed.
    UNITREE_LEGGED_SDK::HighCmd c{};udp_->InitCmdData(c);
    while(true){
      udp_->Recv();UNITREE_LEGGED_SDK::HighState state{};udp_->GetRecv(state);
      const double t=steady();const auto current=udp_->udpState;
      const bool valid=current.RecvCount!=previous.RecvCount && current.RecvCRCError==previous.RecvCRCError && current.FlagError==previous.FlagError;
      previous=current;
      if(valid)update_state(state,t);
      sequence.update(t,t-state_time_<.25,mode_,body_stationary_,physical_ok_);
      c.mode=sequence.mode;c.gaitType=go1_nav::visitor_gait(c.mode);c.speedLevel=0;
      c.velocity[0]=0;c.velocity[1]=0;c.yawSpeed=0;
      udp_->SetSend(c);udp_->Send();
      if(sequence.reason!=last_reason){
        std::fprintf(stderr,"GO1_SHUTDOWN %s command_mode=%d feedback_mode=%d elapsed=%.2fs\n",sequence.reason.c_str(),int(c.mode),mode_,t-begin);
        last_reason=sequence.reason;
      }
      if(sequence.done)break;
      std::this_thread::sleep_for(2ms);
    }
  }
  void run() {
    try {
      unsigned long long packets=0,crc_errors=0,flag_errors=0;bool have_packet=false;
      // Match visitor transport: initialize SDK command metadata once. Every
      // send still replaces mode and ALL velocity fields from fresh decisions.
      UNITREE_LEGGED_SDK::HighCmd c{};udp_->InitCmdData(c);
      while(!stop_) {
        udp_->Recv();UNITREE_LEGGED_SDK::HighState s{};udp_->GetRecv(s);double t=steady();
        {
          std::lock_guard<std::mutex> g(mutex_);
          const auto stats=udp_->udpState;
          if(last_loop_>0.)max_loop_gap_=std::max(max_loop_gap_,t-last_loop_);
          last_loop_=t;recv_count_=stats.RecvCount;recv_crc_errors_=stats.RecvCRCError;recv_flag_errors_=stats.FlagError;
          send_count_=stats.SendCount;send_errors_=stats.SendError;
          bool new_valid=stats.RecvCount!=packets && stats.RecvCRCError==crc_errors && stats.FlagError==flag_errors;
          packets=stats.RecvCount;crc_errors=stats.RecvCRCError;flag_errors=stats.FlagError;
          if(new_valid) {
            if(have_packet){
              max_receive_gap_=std::max(max_receive_gap_,t-state_time_);
              if(phase_==3&&t-state_time_>=.25)telemetry_.note_gap(t,t-state_time_);
            }
            have_packet=true;update_state(s,t);
          }
          bool fresh=have_packet&&t-state_time_<.25;
          telemetry_.update(t,state_time_,phase_==3,body_stationary_,mode_);
          if(!telemetry_.fault.empty()&&fault_.empty())fault_=telemetry_.fault;
          const bool motion_fresh=fresh&&telemetry_.allowed;
          if(fresh&&posture_ever_ready_&&mode_!=0&&mode_!=1&&mode_!=2&&fault_.empty())fault_="ROBOT_MODE_CHANGED";
          startup_.update(t,fresh,mode_,body_stationary_,!fault_.empty(),phase_==3);phase_=startup_.phase;
          if(!startup_.fault.empty()&&fault_.empty())fault_=startup_.fault;
          c.mode=startup_.command_mode();c.gaitType=go1_nav::visitor_gait(c.mode);c.speedLevel=0;
          auto requested=go1_nav::command_at(command_,t,executor_,phase_==3,motion_fresh,!fault_.empty());
          if(requested.received<=telemetry_.command_after)requested={};
          requested_y_=requested.vy;requested_v_=requested.vx;requested_w_=requested.wz;
          auto command=posture_.update(t,phase_==3,motion_fresh,mode_,body_stationary_,requested,!fault_.empty());
          if(!posture_.fault.empty()&&fault_.empty())fault_=posture_.fault;
          if(posture_.ready)posture_ever_ready_=true;
          if(phase_==3&&startup_.stage_age(t)>20.&&!posture_ever_ready_&&motion_fresh&&fault_.empty())fault_="STANDING_POSTURE_NOT_READY";
          if(!fault_.empty()){
            command={};
            // Preserve supported stop/remote-selected postures rather than
            // overriding a remote stand-down or damping request with mode 2.
            stop_mode_=go1_nav::hold_feedback_mode(mode_);
            if(fault_mode_<0){
              fault_mode_=mode_;fault_command_mode_=c.mode;
              std::ostringstream snapshot;snapshot<<"{\"reason\":\""<<fault_<<"\",\"battery\":"<<battery_
                <<",\"state_age_s\":"<<t-state_time_<<",\"mode\":"<<mode_<<",\"phase\":"<<phase_
                <<",\"recv_count\":"<<recv_count_<<",\"recv_crc_errors\":"<<recv_crc_errors_
                <<",\"recv_flag_errors\":"<<recv_flag_errors_<<",\"sdk_loop_gap_max_s\":"<<max_loop_gap_
                <<",\"telemetry_episodes\":"<<telemetry_.episodes<<"}";
              fault_snapshot_=snapshot.str();
            }
          }
          c.velocity[0]=static_cast<float>(command.vx);c.velocity[1]=static_cast<float>(command.vy);c.yawSpeed=static_cast<float>(command.wz);
          sent_y_=command.vy;sent_v_=command.vx;sent_w_=command.wz;
          // Faults request zero velocity; they never switch to damping/drop.
          if(!fault_.empty())c.mode=stop_mode_;
          c.gaitType=go1_nav::visitor_gait(c.mode);sent_mode_=c.mode;command_level_flag_=c.levelFlag;
        }
        udp_->SetSend(c);udp_->Send();std::this_thread::sleep_for(2ms);
      }
    } catch(const std::exception& e){std::lock_guard<std::mutex> g(mutex_);fault_="SDK_THREAD_ERROR";command_={};RCLCPP_ERROR(get_logger(),"SDK thread: %s",e.what());}
  }
  int lock_=-1,phase_=0,mode_=-1,battery_=0,stop_mode_=0,sent_mode_=0,fault_mode_=-1,fault_command_mode_=-1,feedback_level_flag_=-1,command_level_flag_=-1;bool fault_logged_=false,posture_ever_ready_=false,body_stationary_=false,physical_ok_=false,already_standing_=true,sit_on_shutdown_=true;
  unsigned long long send_count_=0,send_errors_=0,recv_count_=0,recv_crc_errors_=0,recv_flag_errors_=0;
  double last_loop_=0.,max_loop_gap_=0.,max_receive_gap_=0.;
  std::string fault_snapshot_;go1_nav::TelemetryRecovery telemetry_;
  double state_time_=-1e9,executor_=0,sent_y_=0,requested_y_=0,sent_v_=0,sent_w_=0,last_diagnostic_=0.,last_drop_log_=0.,last_motion_diagnostic_=0.,requested_v_=0.,requested_w_=0.;
  std::string fault_;go1_nav::Command command_;go1_nav::CommandReceiver receiver_;go1_nav::PostureGate posture_;go1_nav::StartupSequence startup_;std::mutex mutex_;std::atomic<bool> stop_{false};std::thread thread_;
  std::unique_ptr<UNITREE_LEGGED_SDK::UDP> udp_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_;rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr sub_;rclcpp::TimerBase::SharedPtr timer_;
};
int main(int argc,char** argv){
  // This branch opens no ROS/SDK connection and cannot command the robot.
  if(argc==2&&std::string(argv[1])=="--build-info"){std::puts(BUILD_ID);return 0;}
  rclcpp::init(argc,argv);try{rclcpp::spin(std::make_shared<Driver>());}catch(const std::exception& e){fprintf(stderr,"Go1 driver error: %s\n",e.what());rclcpp::shutdown();return 1;}rclcpp::shutdown();return 0;
}
