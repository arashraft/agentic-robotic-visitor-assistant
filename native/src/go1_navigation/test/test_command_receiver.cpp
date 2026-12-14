#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include "go1_navigation/command_receiver.hpp"
#include "go1_navigation/startup_sequence.hpp"
#include "go1_navigation/posture_gate.hpp"
using namespace go1_nav;
static void message(CommandReceiver& r,double vx,double age,int64_t stamp,double now){r.receive(true,vx,0,0,0,0,0,age,stamp,now);}
int main(){
  // Reproduce the old startup failure: a legitimate stop delayed 300 ms.
  assert(!valid_command(0,0,0,0,0,0,.3));
  CommandReceiver r;message(r,0.,.3,100,1.);
  assert(r.fault.empty()&&r.command.vx==0.&&r.command.received<0&&r.dropped==1);
  std::cout<<"PASS delayed startup STOP is discarded without faulting posture\n";
  message(r,.2,.01,101,2.);assert(r.command.vx==.2);
  message(r,.2,.3,102,2.02);assert(r.command.vx==0.&&r.fault.empty()&&r.accepted==1);
  message(r,.1,.01,103,2.04);assert(r.command.vx==.1&&r.fault.empty());
  message(r,.2,-.05,104,2.06);assert(r.command.vx==0.&&r.status=="FUTURE_COMMAND_DROPPED");
  message(r,.2,.01,102,2.08);assert(r.command.vx==0.&&r.status=="REORDERED_COMMAND_DROPPED");
  message(r,.2,.01,103,2.09);assert(r.command.vx==0.&&r.fault.empty());
  message(r,.2,.01,105,2.1);assert(r.command.vx==.2);
  message(r,0.,.4,1,2.11);assert(r.command.vx==0.&&r.fault.empty());
  std::cout<<"PASS stale/future/duplicate/reordered packets clear old movement; only a fresh packet resumes\n";
  CommandReceiver late;message(late,.2,.14,200,10.);
  assert(command_at(late.command,10.05,10.05,true,true,false).vx==.2);
  assert(command_at(late.command,10.061,10.061,true,true,false).vx==0.);
  assert(command_at(late.command,10.01,9.7,true,true,false).vx==0.);
  assert(command_at(late.command,10.01,10.01,true,false,false).vx==0.);
  assert(command_at(late.command,10.01,10.01,false,true,false).vx==0.);
  std::cout<<"PASS queue delay consumes deadline; executor, telemetry, and readiness guards still stop\n";
  for(double value:{-.31,.61,std::numeric_limits<double>::quiet_NaN(),std::numeric_limits<double>::infinity()}){
    CommandReceiver bad;message(bad,value,.01,1,0.);assert(bad.fault=="INVALID_MOTOR_COMMAND_VALUES");
    message(bad,.1,.01,2,.02);assert(bad.command.vx==0.&&!bad.fault.empty());
  }
  CommandReceiver frame;frame.receive(false,0,0,0,0,0,0,.01,1,0.);assert(frame.fault=="INVALID_MOTOR_COMMAND_FRAME");
  CommandReceiver lateral;lateral.receive(true,0,.31,0,0,0,0,.01,1,0.);assert(!lateral.fault.empty());
  CommandReceiver yaw;yaw.receive(true,0,0,0,0,0,.91,.01,1,0.);assert(!yaw.fault.empty());
  std::cout<<"PASS wrong frame, invalid axes, NaN and excessive speed remain latched faults\n";
  CommandReceiver omni;omni.receive(true,.5,.2,0,0,0,.8,.01,1,10.);
  assert(omni.fault.empty()&&omni.command.vy==.2&&omni.command.wz==.8);
  assert(command_at(omni.command,10.3,10.3,true,true,false).vy==0.);
  std::cout<<"PASS omni velocity preserved and lateral deadline stop\n";
  StartupSequence startup;PostureGate posture;CommandReceiver stops;
  for(int i=0;i<400;++i){
    double t=.02*i;int mode=t<1.2?1:2;
    double age=(i%11==0)?.3:((i%17==0)?-.05:.01);
    message(stops,0.,age,100000+i,t);
    startup.update(t,true,mode,true,!stops.fault.empty());
    auto requested=command_at(stops.command,t,t,startup.phase==3,true,!stops.fault.empty());
    auto sent=posture.update(t,startup.phase==3,true,mode,true,requested,!stops.fault.empty());
    assert(startup.fault.empty()&&posture.fault.empty()&&stops.fault.empty());
    assert(sent.vx==0.&&sent.wz==0.);
  }
  assert(startup.phase==3&&posture.ready&&stops.dropped>10);
  std::cout<<"PASS integrated startup reaches readiness despite repeated delayed zero commands, without movement\n";
}
