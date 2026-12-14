#pragma once
#include <cmath>
#include <deque>
#include <string>

namespace go1_nav {
// Runtime-only hold. The 250 ms zero-velocity deadline is unchanged.
// No speed is generated here and no fault can be cleared by this class.
class TelemetryRecovery {
 public:
  bool allowed=false,recovering=false;
  std::string reason="WAITING_FRESH_TELEMETRY",fault;
  unsigned episodes=0,recovered=0;
  double command_after=-1e9;
  void note_gap(double now,double age) {
    if(!was_stale_) {
      was_stale_=true;recovering=true;episodes++;
      if(hold_since_<0.)hold_since_=now;
      recent_.push_back(now);
      while(!recent_.empty()&&now-recent_.front()>10.)recent_.pop_front();
      if(recent_.size()>=3)fault="REPEATED_ROBOT_TELEMETRY_GAPS";
    }
    allowed=false;good_since_=-1.;samples_=0;command_after=now;
    reason="PAUSED_ROBOT_TELEMETRY";
    if(age>=1.)fault="ROBOT_TELEMETRY_STALE";
  }
  void update(double now,double last_packet,bool runtime,bool stationary,int mode) {
    const double age=now-last_packet;
    const bool fresh=std::isfinite(age)&&age>=0.&&age<.25;
    if(!fault.empty()){allowed=false;reason=fault;command_after=now;return;}
    if(!runtime){allowed=fresh;return;}
    if(!fresh){note_gap(now,age);return;}
    was_stale_=false;
    if(!recovering){allowed=true;reason="TELEMETRY_READY";return;}
    allowed=false;command_after=now;reason="TELEMETRY_RECOVERING_AT_ZERO";
    if(now-hold_since_>5.){fault="TELEMETRY_RECOVERY_NOT_SETTLED";return;}
    if(!stationary||(mode!=0&&mode!=1&&mode!=2)) {good_since_=-1.;samples_=0;return;}
    if(good_since_<0.)good_since_=now;
    if(last_packet!=observed_) {observed_=last_packet;samples_++;}
    if(now-good_since_>=1.&&samples_>=10) {
      recovering=false;allowed=true;recovered++;hold_since_=-1.;
      reason="TELEMETRY_READY_NEW_COMMAND_REQUIRED";
      // A command received before this instant must not be replayed.
      command_after=now;
    }
  }
 private:
  bool was_stale_=false;
  double hold_since_=-1.,good_since_=-1.,observed_=-1.;
  unsigned samples_=0;
  std::deque<double> recent_;
};
}
