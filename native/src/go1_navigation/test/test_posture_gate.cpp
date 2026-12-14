#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <algorithm>
#include <cmath>
#include <iostream>
#include "go1_navigation/posture_gate.hpp"
#include "recorded_goal_trace.hpp"
using namespace go1_nav;
static void settle(PostureGate& g,int mode=0){
  assert(g.update(0.,false,true,mode,true,{},false).vx==0.);
  g.update(1.,true,true,mode,true,{},false);assert(!g.ready);
  g.update(3.01,true,true,mode,true,{},false);assert(g.ready);
}
int main(){
  for(int mode:{0,1,2}){
    PostureGate g;settle(g,mode);
    for(int i=0;i<100;++i){auto c=g.update(4.+i*.1,true,true,mode,true,{},false);assert(g.ready&&g.fault.empty()&&c.vx==0.&&c.wz==0.);}
    for(int i=0;i<60;++i){Command wanted{.2,.25,14.+i*.1};auto c=g.update(wanted.received,true,true,mode,true,wanted,false);assert(c.vx==wanted.vx&&c.wz==wanted.wz&&g.ready&&g.fault.empty());}
    auto z=g.update(21.,true,true,mode,true,{},false);assert(z.vx==0.&&z.wz==0.);
  }
  std::cout<<"PASS stationary start has no movement; fresh guarded velocities pass exactly in modes 0/1/2\n";
  PostureGate trace;settle(trace,0);double maximum=0.;
  for(auto row:recorded_goal_trace){
    Command wanted{row.v,row.w,10.+row.t};
    auto out=trace.update(wanted.received,true,true,0,true,wanted,false);
    assert(out.vx==row.v&&out.wz==row.w&&trace.fault.empty());
    maximum=std::max(maximum,out.vx);
  }
  assert(std::abs(maximum-.192928)<1e-9);
  // Extend only the test input past the former abort time; this is not a
  // claim that the real robot moved in the uploaded stationary recording.
  auto continued=trace.update(11.05,true,true,0,true,{.192928,.0192001,11.05},false);
  assert(continued.vx==.192928&&trace.fault.empty());
  std::cout<<"PASS captured startup ramp reaches 0.192928 m/s; no driver cap or one-second abort\n";
  for(int mode:{3,5,6,7,8}){
    PostureGate g;settle(g);auto c=g.update(4.,true,true,mode,true,{.2,0.,4.},false);
    assert(c.vx==0.&&!g.ready&&g.fault=="ROBOT_MODE_CHANGED");
    assert(g.update(5.,true,true,2,true,{.2,0.,5.},false).vx==0.);
  }
  std::cout<<"PASS remote stand-down/damping and unsupported modes latch zero\n";
  for(int mode:{0,1}){
    PostureGate g;settle(g,2);
    assert(g.update(4.,true,true,2,false,{.2,0.,4.},false).vx==.2);
    // Synthetic sequence reproducing the observed ordering: walking was
    // acknowledged, then mode 0 at the fault, then mode 2 22.250581 ms later.
    // The log is sparse; it does not establish the duration of mode 0.
    auto transient=g.update(4.1,true,true,mode,true,{.12,.04,4.1},false);
    assert(transient.vx==.12&&transient.wz==.04&&g.ready&&g.fault.empty());
    auto recovered=g.update(4.122250581,true,true,2,false,{.12,.04,4.122250581},false);
    assert(recovered.vx==.12&&recovered.wz==.04&&g.ready&&g.fault.empty());
    // Modes 0/1 are ambiguous feedback, not proof of motion. Lack of actual
    // motion is bounded independently by the tested ZED response guard.
    for(int i=0;i<200;++i){
      const double t=4.14+i*.02;
      auto c=g.update(t,true,true,i%3,false,{.2,.1,t},false);
      assert(c.vx==.2&&c.wz==.1&&g.ready&&g.fault.empty());
    }
    auto stopped=g.update(9.,true,true,mode,true,{},false);
    assert(stopped.vx==0.&&stopped.wz==0.);
  }
  std::cout<<"PASS 2 -> 0/1 -> 2 feedback changes preserve fresh guarded commands; zero remains zero\n";
  PostureGate unstable;unstable.update(0.,true,true,0,true,{},false);unstable.update(1.,true,true,0,false,{},false);
  unstable.update(2.,true,true,0,true,{},false);unstable.update(3.9,true,true,0,true,{},false);assert(!unstable.ready);
  unstable.update(4.1,true,true,0,true,{},false);assert(unstable.ready);
  PostureGate dead;settle(dead);
  assert(dead.update(4.,true,false,0,true,{.2,.2,4.},false).vx==0.);
  assert(dead.update(4.,true,true,0,true,{.2,.2,4.},true).vx==0.);
  for(Command expired:{command_at({.2,.2,10.},10.21,10.2,true,true,false),command_at({.2,.2,10.},10.1,9.8,true,true,false),command_at({.2,.2,10.},10.1,10.1,true,false,false)}){
    auto c=dead.update(10.1,true,true,0,true,expired,false);assert(c.vx==0.&&c.wz==0.);
  }
  std::cout<<"PASS settling, telemetry, external faults and per-send command/executor deadlines\n";
}
