#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <iostream>
#include "recorded_idle_trace.hpp"
#include "go1_navigation/startup_sequence.hpp"
#include "go1_navigation/posture_gate.hpp"
using namespace go1_nav;
int main(){
  StartupSequence s;PostureGate gate;
  for(int i=0;i<300;++i){
    const double t=.02*i;const int mode=t<3.?6:((i%13==0)?1:0);
    s.update(t,true,mode,true,false);
    auto c=gate.update(t,s.phase==3,true,mode,true,{},false);
    assert(c.vx==0.&&c.wz==0.&&s.fault.empty()&&gate.fault.empty());
    assert(s.command_mode()==(t<3.?6:2));
    assert(visitor_gait(s.command_mode())==1);
    if(t<5.5)assert(!gate.ready);
  }
  assert(s.phase==3&&s.stand_acknowledged&&gate.ready);
  std::cout<<"PASS visitor sequence 6/gait1 -> 2/gait1, idle feedback 0/1 settles without any movement\n";
  StartupSequence idle;
  for(int i=0;i<420;++i)idle.update(.02*i,true,0,true,false);
  assert(idle.phase==1&&!idle.stand_acknowledged&&idle.fault=="STAND_UP_NOT_ACKNOWLEDGED");
  StartupSequence flicker;
  for(int i=0;i<420;++i)flicker.update(.02*i,true,i==10?6:0,true,false);
  assert(!flicker.stand_acknowledged&&flicker.fault=="STAND_UP_NOT_ACKNOWLEDGED");
  std::cout<<"PASS idle without stand acknowledgement and isolated stand-up packet cannot unlock readiness\n";
  for(int initial:{1,2}){
    StartupSequence standing;standing.update(0.,true,initial,true,false);
    assert(standing.phase==2&&standing.command_mode()==2&&standing.stand_acknowledged);
    standing.update(.25,true,0,true,false);standing.update(.51,true,1,true,false);
    assert(standing.phase==3&&standing.fault.empty());
  }
  StartupSequence moving;moving.update(0.,true,1,true,false);
  moving.update(.4,true,0,false,false);moving.update(.6,true,0,true,false);
  moving.update(1.0,true,0,true,false);assert(moving.phase==2);
  moving.update(1.11,true,0,true,false);assert(moving.phase==3);
  std::cout<<"PASS already-standing startup and physical settling independent of idle mode fluctuations\n";
  for(int stage=0;stage<3;++stage){
    StartupSequence remote;
    if(stage>0)remote.update(0.,true,6,true,false);
    if(stage>1){remote.update(.6,true,6,true,false);remote.update(3.1,true,6,true,false);}
    remote.update(3.2,true,7,true,false);assert(remote.fault=="ROBOT_DAMPED_STAND_WITH_REMOTE");
  }
  StartupSequence down;down.update(0.,true,1,true,false);down.update(.1,true,5,false,false);
  assert(down.fault=="STAND_DOWN_DURING_STARTUP");
  StartupSequence stale;stale.update(0.,true,1,true,false);stale.update(.1,false,1,true,false);
  assert(stale.fault=="ROBOT_TELEMETRY_STALE");
  StartupSequence blocked;blocked.update(0.,true,1,true,false);blocked.update(5.,true,0,true,true);
  assert(blocked.phase==2);
  for(int mode:{0,1,2,5,6,7})assert(hold_feedback_mode(mode)==mode);
  assert(hold_feedback_mode(8)==0);
  std::cout<<"PASS stale telemetry, remote stand-down/damping, and existing faults still block startup\n";
  StartupSequence recorded;PostureGate recorded_gate;double first_ready=-1.;
  for(const auto& sample:recorded_idle_trace){
    recorded.update(sample.t,true,sample.mode,sample.stationary,false);
    auto zero=recorded_gate.update(sample.t,recorded.phase==3,true,sample.mode,sample.stationary,{},false);
    assert(zero.vx==0.&&zero.wz==0.&&recorded.fault.empty()&&recorded_gate.fault.empty());
    if(recorded_gate.ready&&first_ready<0.)first_ready=sample.t;
  }
  assert(first_ready>=5.5&&first_ready<8.&&recorded_gate.ready);
  std::cout<<"PASS 838 recorded idle samples: software readiness at "<<first_ready<<"s, all outputs zero (hardware still untested)\n";

}
