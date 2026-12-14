#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <iostream>
#include "go1_navigation/startup_sequence.hpp"
#include "go1_navigation/posture_gate.hpp"
#include "go1_navigation/shutdown_sequence.hpp"
using namespace go1_nav;
int main(){
  for(int initial:{0,1,2}){
    StartupSequence s(true);PostureGate gate;
    for(int i=0;i<350;++i){
      double t=i*.01;int mode=i==0?initial:(i%9==0?1:0);
      s.update(t,true,mode,true,false);
      Command out=gate.update(t,s.phase==3,true,mode,true,{},false);
      assert(s.command_mode()==2&&s.fault.empty()&&gate.fault.empty());
      assert(out.vx==0&&out.wz==0);
    }
    assert(s.phase==3&&gate.ready&&s.stand_acknowledged);
    Command wanted{.2,.2,3.5};
    auto bounded=gate.update(3.5,true,true,0,true,wanted,false);
    assert(bounded.vx==wanted.vx&&bounded.wz==wanted.wz);
    auto walking=gate.update(3.6,true,true,2,false,wanted,false);
    assert(walking.vx==wanted.vx&&walking.wz==wanted.wz);
    auto stop=gate.update(3.7,true,true,0,true,{},false);
    assert(stop.vx==0&&stop.wz==0&&gate.fault.empty());
  }
  std::cout<<"PASS already-standing feedback 0/1/2: no mode 6, no startup velocity; goal-only guarded velocity\n";
  for(int invalid:{3,5,6,7,8}){
    StartupSequence s(true);s.update(0,true,invalid,true,false);
    assert(!s.fault.empty()&&!s.stand_acknowledged&&s.command_mode()!=6);
  }
  StartupSequence unstable(true);
  for(int i=0;i<149;++i)unstable.update(i*.1,true,0,false,false);
  assert(unstable.phase==2);
  unstable.update(15.1,true,0,false,false);assert(!unstable.fault.empty());
  StartupSequence stale(true);stale.update(0,true,0,true,false);stale.update(.3,false,0,true,false);assert(!stale.fault.empty());
  std::cout<<"PASS unexpected posture, stale telemetry and unsettled body remain blocked\n";
  ShutdownSequence sit(true);double first_sit=-1.;
  for(int i=0;i<450&&!sit.done;++i){
    double t=i*.01;bool still=t>=.2;int feedback=t<.6?0:5;
    sit.update(t,true,feedback,still,true);
    assert(sit.mode==2||sit.mode==5);
    if(sit.mode==5&&first_sit<0.)first_sit=t;
  }
  assert(first_sit>=.5&&sit.done&&sit.mode==5&&sit.stand_down_acknowledged);
  assert(sit.reason=="SHUTDOWN_STAND_DOWN_ACKNOWLEDGED");
  ShutdownSequence idle_feedback(true);
  for(int i=0;i<450&&!idle_feedback.done;++i)idle_feedback.update(i*.01,true,0,true,true);
  assert(idle_feedback.done&&idle_feedback.mode==5&&!idle_feedback.stand_down_acknowledged);
  assert(idle_feedback.reason=="SHUTDOWN_STAND_DOWN_UNCONFIRMED");
  std::cout<<"PASS brake then mode 5 for three seconds; absent mode acknowledgement is reported honestly\n";
  ShutdownSequence moving(true);
  for(int i=0;i<200&&!moving.done;++i){moving.update(i*.01,true,2,false,true);assert(moving.mode!=5);}
  assert(moving.done&&moving.reason=="SHUTDOWN_NOT_STATIONARY");
  for(int phase:{0,1}){
    for(int fault:{0,1,2}){
      ShutdownSequence aborted(true);
      if(phase==1){aborted.update(0,true,0,true,true);aborted.update(.31,true,0,true,true);assert(aborted.mode==5);}
      aborted.update(.5,fault!=0,fault==2?7:0,true,fault!=1);
      assert(aborted.done&&aborted.mode!=5);
    }
  }
  ShutdownSequence off(false);off.update(0,true,2,true,true);assert(off.done&&off.mode==2);
  ShutdownSequence down(true);down.update(0,true,5,false,true);assert(down.mode==5);
  std::cout<<"PASS stale/unsafe/remote-damped shutdown is bounded and never requests a new stand-down\n";
}
