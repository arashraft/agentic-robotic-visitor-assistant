#pragma once
#include <cmath>
#include <cstdint>
#include <string>
#include "go1_navigation/command_deadline.hpp"

namespace go1_nav {
// Transport timing failures mean STOP, not "the robot lost its posture".
// Every rejected message clears the active command. It never refreshes or
// preserves an older nonzero command. Invalid content remains a latched fault.
class CommandReceiver {
 public:
  Command command;
  std::string fault;
  std::string status="WAITING_FOR_COMMAND";
  std::string last_drop="none";
  uint64_t accepted=0,dropped=0;
  double last_age=0.,last_drop_age=0.;
  int64_t last_stamp=-1;
  void receive(bool frame_ok,double vx,double vy,double vz,double wx,double wy,
               double wz,double age,int64_t stamp,double received) {
    command={};last_age=age;
    if(!fault.empty()){status="LATCHED_INVALID_COMMAND";return;}
    if(!frame_ok){fault="INVALID_MOTOR_COMMAND_FRAME";status=fault;return;}
    // Validate velocity content independently from packet age.
    if(!valid_command(vx,vy,vz,wx,wy,wz,0.)){
      fault="INVALID_MOTOR_COMMAND_VALUES";status=fault;return;
    }
    if(!std::isfinite(age)||!std::isfinite(received)||stamp<=0){drop("INVALID_COMMAND_TIME",age);return;}
    if(age>=.15){drop("STALE_COMMAND_DROPPED",age);return;}
    if(age<-.02){drop("FUTURE_COMMAND_DROPPED",age);return;}
    if(stamp<=last_stamp){drop("REORDERED_COMMAND_DROPPED",age);return;}
    last_stamp=stamp;++accepted;
    // Charge accepted queue delay against the existing 200 ms deadline.
    command={vx,wz,received-(age>0.?age:0.),vy};status=(vx==0.&&vy==0.&&wz==0.)?"STOP_COMMAND":"FRESH_COMMAND";
  }
 private:
  void drop(const char* reason,double age){
    ++dropped;last_drop=reason;last_drop_age=age;status=reason;
  }
};
}
