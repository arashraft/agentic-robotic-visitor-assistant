#pragma once
#include <string>
namespace go1_nav {
// Match the audited visitor driver: position stand-up 6, then velocity mode 2
// with a ZERO target. Feedback 0/1/2 at rest is not a walking acknowledgement.
// Idle 0 alone cannot establish posture: first observe a sustained stand-up
// acknowledgement (or an already-standing 1/2), then settle at zero velocity.
class StartupSequence {
 public:
  explicit StartupSequence(bool already_standing=false):already_standing_(already_standing){}
  int phase=0;
  bool stand_acknowledged=false;
  std::string fault;
  std::string reason="WAITING_FOR_TELEMETRY";
  int command_mode() const {return phase==0?0:(phase==1?6:2);}
  double stage_age(double now) const {return stage_<0.?0.:now-stage_;}
  void update(double now,bool fresh,int feedback,bool stationary,bool external_fault,bool supervised_runtime_hold=false){
    if(begin_<0.)begin_=now;
    if(external_fault||!fault.empty())return;
    if(!fresh){
      if(phase==3&&supervised_runtime_hold){reason="RUNTIME_TELEMETRY_HOLD";return;}
      if(phase>0)fault="ROBOT_TELEMETRY_STALE";
      else if(now-begin_>10.)fault="NO_ROBOT_TELEMETRY";
      return;
    }
    if(feedback==7&&phase<3){fault="ROBOT_DAMPED_STAND_WITH_REMOTE";return;}
    if(phase<3&&feedback!=0&&feedback!=1&&feedback!=2&&feedback!=5&&feedback!=6){
      fault="UNSUPPORTED_INITIAL_ROBOT_MODE";return;
    }
    if(phase==0){
      // The navigation launch explicitly asserts that the operator has already
      // stood the robot up. Mode 0 is ambiguous; this is NOT automatic physical
      // posture recognition. Keep telemetry, body-settling and motion gates.
      if(already_standing_ && feedback!=0 && feedback!=1 && feedback!=2){
        fault="EXPECTED_ALREADY_STANDING_ROBOT";return;
      }
      stand_acknowledged=already_standing_||(feedback==1||feedback==2);
      phase=stand_acknowledged?2:1;stage_=now;
    }
    if(phase==1){
      reason="VISITOR_STARTUP_STAND_UP_6";
      if(feedback==6||feedback==1||feedback==2){
        if(ack_since_<0.)ack_since_=now;
        if(now-ack_since_>=.5)stand_acknowledged=true;
      }else ack_since_=-1.;
      if(stand_acknowledged&&feedback==5){fault="STAND_DOWN_DURING_STARTUP";return;}
      if(stage_age(now)>=3.&&stand_acknowledged){
        phase=2;stage_=now;stable_since_=-1.;
      }else if(stage_age(now)>8.){fault="STAND_UP_NOT_ACKNOWLEDGED";return;}
    }
    if(phase==2){
      reason=already_standing_?"ALREADY_STANDING_SETTLE_AT_ZERO":"VISITOR_STARTUP_WALK_2_AT_ZERO";
      if(feedback==5){fault="STAND_DOWN_DURING_STARTUP";return;}
      // A 0/1/2 transition at zero target does not reset physical settling.
      if((feedback==0||feedback==1||feedback==2)&&stationary){
        if(stable_since_<0.)stable_since_=now;
        if(now-stable_since_>=.5){phase=3;stage_=now;}
      }else stable_since_=-1.;
      if(phase==2&&stage_age(now)>15.)fault="BODY_NOT_SETTLED_AFTER_STAND_UP";
    }
    if(phase==3)reason=already_standing_?"ALREADY_STANDING_READY":"VISITOR_STARTUP_COMPLETE";
  }
 private:
  bool already_standing_;
  double begin_=-1.,stage_=-1.,stable_since_=-1.,ack_since_=-1.;
};
inline int hold_feedback_mode(int mode){
  return mode==0||mode==1||mode==2||mode==5||mode==6||mode==7?mode:0;
}
// The visitor driver's stand_up() and walk_w_vel() both selected TROT (1).
inline int visitor_gait(int command_mode){return command_mode==6||command_mode==2?1:0;}
}
