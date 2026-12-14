#pragma once
#include <cmath>
#include <string>
#include "go1_navigation/command_deadline.hpp"

namespace go1_nav {
// Pure state machine; no ROS, SDK, sockets, or automatically generated movement.
// Input command must already have passed command_at() and the navigation guard.
class PostureGate {
 public:
  bool ready=false;
  std::string fault;
  std::string reason="WAITING_FOR_STAND_SEQUENCE";
  Command update(double now, bool stand_sequence_done, bool fresh, int mode,
                 bool stationary, Command requested, bool external_fault) {
    ready=false;
    if(!fault.empty()){reason=fault;return {};}
    if(external_fault){reason="DRIVER_FAULT";return {};}
    if(!fresh){settled_since_=-1.;reason="WAITING_FOR_FRESH_TELEMETRY";return {};}
    if(!stand_sequence_done){settled_since_=-1.;reason="STAND_UP_SEQUENCE";return {};}
    if(mode!=0&&mode!=1&&mode!=2){
      settled_since_=-1.;reason="WAITING_FOR_IDLE_STAND_OR_WALK_MODE";
      if(established_){fault="ROBOT_MODE_CHANGED";reason=fault;}
      return {};
    }
    if(!established_){
      if(!stationary){settled_since_=-1.;reason="WAITING_FOR_STATIONARY_BODY";return {};}
      // StartupSequence has already acknowledged standing. At zero target,
      // 0/1/2 feedback changes do not mean the robot physically changed pose.
      if(settled_since_<0.)settled_since_=now;
      if(now-settled_since_<2.){reason="SETTLING_STANDING_POSTURE";return {};}
      established_=true;
    }
    ready=true;
    const bool moving=std::abs(requested.vx)>1e-6||std::abs(requested.vy)>1e-6||std::abs(requested.wz)>1e-6;
    if(!moving){
      reason=mode==0?"IDLE_STANDING_READY":(mode==1?"STANDING_READY":"WALKING_MODE_READY");
      return {};
    }
    // Pass the *already guarded* velocity exactly, as the visitor driver does.
    // Recorded feedback returned to 2 within 22.250581 ms of a mode-0 fault.
    // Modes 0/1/2 are diagnostic here, including AFTER a mode-2 sample. A single
    // mode-0/1 sample is not reliable evidence of a failed physical transition.
    // Actual ZED pose response is supervised in lease_bridge (3 active seconds,
    // sufficient commanded travel, and explicit zero/latch on no response).
    // Keep command_at() deadlines, physical checks and explicit remote modes.
    reason=mode==2?"WALKING_CONFIRMED":"GUARDED_VELOCITY_MODE_UNCONFIRMED";
    return requested;
  }
 private:
  bool established_=false;
  double settled_since_=-1.;
};
}
