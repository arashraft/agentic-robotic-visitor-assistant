#pragma once
#include <string>
#include "go1_navigation/startup_sequence.hpp"
namespace go1_nav {
// No velocity output exists in this controller: all shutdown packets are zero.
// It runs in the driver after its ROS command loop has stopped.
class ShutdownSequence {
 public:
  explicit ShutdownSequence(bool permitted):permitted_(permitted){}
  bool done=false,stand_down_acknowledged=false;
  int mode=0;
  std::string reason="SHUTDOWN_BRAKING";
  void update(double now,bool fresh,int feedback,bool stationary,bool physical_ok){
    if(done)return;
    mode=hold_feedback_mode(feedback);
    if(begin_<0.)begin_=now;
    if(!permitted_){done=true;reason="SHUTDOWN_HOLD_ONLY";return;}
    if(!fresh){done=true;reason="SHUTDOWN_NO_FRESH_TELEMETRY";return;}
    if(!physical_ok){done=true;reason="SHUTDOWN_BODY_STATE_UNSAFE";return;}
    if(feedback!=0&&feedback!=1&&feedback!=2&&feedback!=5){
      done=true;reason="SHUTDOWN_REMOTE_OR_UNSUPPORTED_MODE";return;
    }
    if(sit_since_<0.){
      mode=2;reason="SHUTDOWN_BRAKING";
      if(stationary){if(still_since_<0.)still_since_=now;}else still_since_=-1.;
      // Never override an already selected stand-down with walking mode.
      if(feedback==5 || (still_since_>=0. && now-still_since_>=.30))sit_since_=now;
      else if(now-begin_>=1.5){done=true;reason="SHUTDOWN_NOT_STATIONARY";return;}
    }
    if(sit_since_>=0.){
      mode=5;reason="SHUTDOWN_STAND_DOWN_REQUESTED";
      if(feedback==5)stand_down_acknowledged=true;
      if(now-sit_since_>=3.){
        done=true;
        reason=stand_down_acknowledged&&stationary?"SHUTDOWN_STAND_DOWN_ACKNOWLEDGED":"SHUTDOWN_STAND_DOWN_UNCONFIRMED";
      }
    }
  }
 private:
  bool permitted_;
  double begin_=-1.,still_since_=-1.,sit_since_=-1.;
};
}
