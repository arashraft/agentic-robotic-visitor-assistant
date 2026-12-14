#pragma once
#include <cmath>
namespace go1_nav {
struct Command { double vx=0.,wz=0.,received=-1e9,vy=0.; };
inline bool valid_command(double vx,double vy,double vz,double wx,double wy,double wz,double age) {
  return std::isfinite(vx)&&std::isfinite(vy)&&std::isfinite(vz)&&std::isfinite(wx)&&std::isfinite(wy)&&std::isfinite(wz)&&std::isfinite(age)
    && vx>=-.3001 && vx<=.6001 && std::hypot(vx,vy)<=.6001 && std::abs(vy)<=.3001 && std::abs(wz)<=.9001 && std::abs(vz)+std::abs(wx)+std::abs(wy)<1e-6 && age>=-.02 && age<.15;
}
inline Command command_at(Command c,double now,double executor,bool ready,bool state_fresh,bool fault) {
  if (!ready||!state_fresh||fault||now-c.received>.20||now-executor>.25) return Command{};
  return c;
}
}
