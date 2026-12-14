#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <iostream>
#include "go1_navigation/telemetry_recovery.hpp"
#include "go1_navigation/startup_sequence.hpp"
#include "go1_navigation/command_deadline.hpp"
using namespace go1_nav;
int main(){
  TelemetryRecovery t;t.update(10,10,true,true,2);assert(t.allowed);
  t.update(10.249,10,true,false,2);assert(t.allowed);
  t.update(10.251,10,true,false,2);assert(!t.allowed&&t.fault.empty()&&t.episodes==1);
  Command previous;previous.vx=.5;previous.received=10.3;
  assert(command_at(previous,10.31,10.31,true,t.allowed,false).vx==0.);
  // New samples cannot restore motion immediately, or while the body moves.
  for(int i=0;i<10;++i){double now=10.32+.02*i;t.update(now,now,true,false,2);assert(!t.allowed);}
  for(int i=0;i<50;++i){double now=10.6+.02*i;t.update(now,now,true,true,2);assert(!t.allowed);}
  t.update(11.61,11.61,true,true,2);assert(t.allowed&&!t.recovering&&t.recovered==1);
  assert(previous.received<t.command_after);
  // Persistent and repeated gaps latch, even after packets return.
  TelemetryRecovery lost;lost.update(20,20,true,true,2);lost.update(21.01,20,true,true,2);
  assert(!lost.allowed&&lost.fault=="ROBOT_TELEMETRY_STALE");
  lost.update(22,22,true,true,2);assert(!lost.allowed&&!lost.fault.empty());
  TelemetryRecovery repeated;
  for(double now:{30.,31.,32.}){repeated.note_gap(now,.26);repeated.update(now,now,true,true,2);}
  assert(!repeated.fault.empty()&&!repeated.allowed&&repeated.episodes==3);
  TelemetryRecovery busy;busy.note_gap(40,.26);
  for(int i=0;i<260;++i){double now=40+.02*i;busy.update(now,now,true,false,2);assert(!busy.allowed);}
  assert(busy.fault=="TELEMETRY_RECOVERY_NOT_SETTLED");
  TelemetryRecovery stopped;stopped.note_gap(50,.26);
  for(int i=0;i<60;++i){double now=50+.02*i;stopped.update(now,now,true,true,5);assert(!stopped.allowed);}
  StartupSequence startup(true);startup.update(0,true,1,true,false);startup.update(.51,true,1,true,false);
  assert(startup.phase==3);startup.update(.6,false,1,true,false,true);assert(startup.fault.empty());
  StartupSequence initial(true);initial.update(0,true,1,true,false);initial.update(.1,false,1,true,false,true);
  assert(initial.fault=="ROBOT_TELEMETRY_STALE");
  std::cout<<"PASS telemetry: immediate zero, stationary fresh dwell, old-command cutoff, persistent/repeated latches, startup unchanged\n";
}
