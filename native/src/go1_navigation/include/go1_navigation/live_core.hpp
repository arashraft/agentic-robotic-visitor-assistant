#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include <deque>
namespace go1_live {
// -1: passed without acceptance; 0: wait for matching accepted odometry;
// +1: exact approved capture. Never authorize interpolation across a rejection.
class ApprovedCaptures {
 std::deque<int64_t> stamps_;
 public:
 void add(int64_t stamp){
  if(stamp<0||(!stamps_.empty()&&stamp<=stamps_.back()))return;
  stamps_.push_back(stamp);if(stamps_.size()>90)stamps_.pop_front();
 }
 int check(int64_t stamp)const{
  if(std::find(stamps_.begin(),stamps_.end(),stamp)!=stamps_.end())return 1;
  return !stamps_.empty()&&stamp<stamps_.back()?-1:0;
 }
};
struct Point {double x=0,y=0,z=0;};
struct Pose {double x=0,y=0,yaw=0;};
struct Velocity {double x=0,y=0,w=0;};
inline bool finite(Point p){return std::isfinite(p.x)&&std::isfinite(p.y)&&std::isfinite(p.z);}
inline Pose advance(Pose p,Velocity v,double dt){
 double a=p.yaw+v.w*dt*.5;
 p.x+=(std::cos(a)*v.x-std::sin(a)*v.y)*dt;
 p.y+=(std::sin(a)*v.x+std::cos(a)*v.y)*dt;p.yaw+=v.w*dt;return p;
}
// Time is the advancing camera capture time. Occupancy is independent of map
// publication time. New valid rays can clear old voxels even during a maneuver.
class World {
 public:
 double res=.05,ox=0,oy=0,range=3.,height=.10,top=1.5,history=3.,forward_history=.25;
 int width=0,height_cells=0,nz=15;bool maneuver=false;
 double capture=-1e9;
 std::vector<int8_t> prior;
 std::unordered_map<int64_t,double> occupied;
 int cell(double x,double y) const {
  int ix=int(std::floor((x-ox)/res)),iy=int(std::floor((y-oy)/res));
  return ix>=0&&iy>=0&&ix<width&&iy<height_cells?iy*width+ix:-1;
 }
 Point center(int c)const{return {ox+(c%width+.5)*res,oy+(c/width+.5)*res,0};}
 int64_t key(Point p) const {int c=cell(p.x,p.y),z=int(std::floor(p.z/.1));return c<0||z<1||z>=nz?-1:int64_t(c)*nz+z;}
 void setup(int w,int h,double r,double x,double y,const std::vector<int8_t>& base){
  if(!std::isfinite(r+x+y)||w<1||h<1||w>1200||h>1200||base.size()!=size_t(w*h)||r<.02||r>.2)throw std::runtime_error("Invalid world grid");
  if(w!=width||h!=height_cells||r!=res||x!=ox||y!=oy){occupied.clear();capture=-1e9;}
  width=w;height_cells=h;res=r;ox=x;oy=y;prior=base;
 }
 bool update(double t,Point origin,const std::vector<Point>& points,Pose body,bool turning){
  if(!std::isfinite(t)||t<=capture||!finite(origin)||prior.empty())return false;
  maneuver=turning;
  // Ray pass first, endpoint marking second: occupied wins within one capture.
  for(auto p:points){
   if(!finite(p))continue;
   double dx=p.x-origin.x,dy=p.y-origin.y,dz=p.z-origin.z;
   double len=std::sqrt(dx*dx+dy*dy+dz*dz);if(len<.2)continue;
   // Only valid returns; no synthesized rays for masked/invalid depth pixels.
   double end=std::min(len-.10,range+1.);int steps=int(end/.05);
   for(int i=1;i<=steps;i++){double a=(i*.05)/len;Point q{origin.x+dx*a,origin.y+dy*a,origin.z+dz*a};
    if(std::hypot(q.x-body.x,q.y-body.y)>range)continue;
    auto k=key(q);if(k>=0)occupied.erase(k);}
  }
  for(auto p:points)if(finite(p)&&p.z>=height&&p.z<top&&std::hypot(p.x-body.x,p.y-body.y)<=range){auto k=key(p);if(k>=0)occupied[k]=t;}
  for(auto it=occupied.begin();it!=occupied.end();){auto p=center(int(it->first/nz));
   if(std::hypot(p.x-body.x,p.y-body.y)>range || t-it->second>history){it=occupied.erase(it);}else ++it;}
  capture=t;return true;
 }
 std::vector<int8_t> map(double ttl=-1.)const {
  auto out=prior;if(ttl<0)ttl=maneuver?history:forward_history;
  for(auto &kv:occupied)if(capture-kv.second<=ttl){
   size_t c=size_t(kv.first/nz);if(c<out.size())out[c]=100;
  }return out;
 }
 // Planner/search must see the recent obstacles BEFORE a maneuver starts.
 // Fresh clearing rays and capture-time expiry still remove departed people.
 std::vector<int8_t> planning_map()const{return map(history);}
};
struct Collision {
 const char* kind="NONE";int cell=-1,cost=0;Point point;Pose pose;double at_s=0;
};
inline bool footprint_clear(const World& g,const std::vector<int8_t>& map,Pose p,double l,double w,Collision* hit=nullptr){
 // Test every cell intersecting a conservative filled rectangle, not only edges.
 double rad=std::hypot(l,w)+g.res;int c0=g.cell(p.x-rad,p.y-rad),c1=g.cell(p.x+rad,p.y+rad);
 if(c0<0||c1<0||map.size()!=size_t(g.width*g.height_cells)){
  if(hit){hit->kind=map.size()!=size_t(g.width*g.height_cells)?"INVALID_GRID":"GRID_EXTENT";hit->pose=p;}
  return false;
 }
 double cs=std::cos(p.yaw),sn=std::sin(p.yaw),pad=g.res*.708;
 for(int y=c0/g.width;y<=c1/g.width;y++)for(int x=c0%g.width;x<=c1%g.width;x++){
  int c=y*g.width+x;auto q=g.center(c);double dx=q.x-p.x,dy=q.y-p.y;
  if(std::abs(cs*dx+sn*dy)<=l+pad&&std::abs(-sn*dx+cs*dy)<=w+pad&&map[c]!=0){
   if(hit){hit->cell=c;hit->point=q;hit->pose=p;hit->cost=map[c];
    hit->kind=map[c]<0?"UNKNOWN_CELL":(size_t(c)<g.prior.size()&&g.prior[c]!=0?"BOUNDARY_PRIOR":"OBSERVED_OBSTACLE");}
   return false;
  }
 }return true;
}
inline bool swept_clear(const World& g,const std::vector<int8_t>& map,Pose p,Velocity v,double l,double w,double delay=.15,Collision* hit=nullptr){
 if(hit)*hit=Collision{};
 double duration=delay+std::max(std::hypot(v.x,v.y)/.8,std::abs(v.w)/1.6);
 int n=std::max(1,int(std::ceil(duration/.025)));double dt=duration/n;
 for(int i=0;i<=n;i++){
  if(!footprint_clear(g,map,p,l,w,hit)){if(hit)hit->at_s=i*dt;return false;}
  p=advance(p,v,dt);
 }return true;
}
}
