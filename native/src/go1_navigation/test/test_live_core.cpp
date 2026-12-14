#include "go1_navigation/live_core.hpp"
#include <cassert>
#include <chrono>
#include <iostream>
using namespace go1_live;
World room(){World g;std::vector<int8_t>p(140*120,0);for(int y=0;y<120;y++)for(int x=0;x<140;x++)if(x<10||y<10||x>=130||y>=110)p[y*140+x]=100;g.setup(140,120,.05,-3.5,-3.,p);return g;}
int main(){
 {go1_live::ApprovedCaptures a;assert(a.check(100)==0);a.add(100);assert(a.check(100)==1);
  assert(a.check(101)==0);a.add(102);assert(a.check(101)==-1);assert(a.check(102)==1);
  a.add(101);assert(a.check(101)==-1);for(int64_t i=103;i<210;i++)a.add(i);assert(a.check(100)==-1);}

 auto g=room();Point sensor{.18,.025,.5};Pose p{0,0,0};Point obstacle{1.025,.025,.45};int cell=g.cell(obstacle.x,obstacle.y);
 assert(g.update(1.,sensor,{obstacle},p,false));assert(g.map()[cell]==100);
 assert(!g.update(1.,sensor,{},p,false));assert(g.map()[cell]==100);
 g.update(1.1,sensor,{{2.025,.025,.45}},p,false);assert(g.map()[cell]==0);
 std::cout<<"PASS valid ray clears previous obstacle; repeated stamp cannot refresh\n";
 g=room();g.update(1.,sensor,{obstacle},p,false);g.update(1.1,sensor,{},p,true);assert(g.map()[cell]==100);
 g.update(3.9,sensor,{},p,true);assert(g.map()[cell]==100);g.update(4.2,sensor,{},p,true);assert(g.map()[cell]==0);
 std::cout<<"PASS 3 s recent-capture cache and expiry during maneuvers\n";
 g=room();g.update(1.,sensor,{obstacle},p,false);g.update(1.5,sensor,{},p,false);assert(g.map()[cell]==0);
 g.update(1.6,sensor,{},p,true);assert(g.map()[cell]==100);g.update(1.7,sensor,{{2.025,.025,.45}},p,true);assert(g.map()[cell]==0);
 std::cout<<"PASS recent cache restored for maneuver and fresh rays clear cached obstacles\n";
 g=room();g.update(1.,sensor,{obstacle},p,false);g.update(1.5,sensor,{},p,false);
 assert(g.map(g.forward_history)[cell]==0);assert(g.planning_map()[cell]==100);
 auto before_turn=g.planning_map();g.update(1.6,sensor,{},p,true);
 assert(g.planning_map()==before_turn);
 g.update(1.7,sensor,{{2.025,.025,.45}},p,true);assert(g.planning_map()[cell]==0);
 g.update(2.,sensor,{obstacle},p,true);g.update(5.1,sensor,{},p,false);
 assert(g.planning_map()[cell]==0);assert(g.planning_map()[0]==100);
 std::cout<<"PASS planner sees maneuver history before turn; rays/expiry clear obstacle, boundary stays\n";
 g=room();g.update(1.,sensor,{{1.025,.025,.099}},p,false);assert(g.map()[cell]==0);
 g.update(1.1,sensor,{{1.025,.025,.105}},p,false);assert(g.map()[cell]==100);
 g.update(1.2,sensor,{},Pose{-2.5,0,0},true);assert(g.map()[cell]==0);
 std::cout<<"PASS 10 cm height and 3 m spatial eviction\n";
 g=room();auto map=g.map();assert(footprint_clear(g,map,p,.44,.34));assert(swept_clear(g,map,p,{.6,.0,.0},.44,.34));
 map[g.cell(.1,.1)]=100;assert(!footprint_clear(g,map,p,.44,.34));
 map=g.map();map[g.cell(.025,.625)]=100;assert(!swept_clear(g,map,p,{0,.3,0},.44,.34,.5));
 map=g.map();map[g.cell(-.625,.025)]=100;assert(!swept_clear(g,map,p,{-.3,0,0},.44,.34,.5));
 map=g.map();map[g.cell(.075,.525)]=100;assert(!swept_clear(g,map,p,{0,0,.9},.44,.34,.5));
 std::cout<<"PASS filled body, reverse/side/rotation swept collisions\n";
 // Recorded search behavior capped .9 rad/s to .3 only AFTER this check.
 // A nearby cell intersects the faster sweep, not the intended slow sweep.
 map=g.map();int corner=g.cell(.275,.475);map[corner]=100;Collision hit;
 assert(!swept_clear(g,map,p,{0,0,.9},.465,.365,.13,&hit));
 assert(hit.cell==corner&&std::string(hit.kind)=="OBSERVED_OBSTACLE"&&hit.at_s>0);
 assert(swept_clear(g,map,p,{0,0,.3},.465,.365,.13,&hit));
 assert(std::string(hit.kind)=="NONE");
 // Limiting requested speed must NOT relax measured-motion braking.
 assert(!swept_clear(g,map,p,{0,0,.9},.465,.365,.13,&hit));
 map=g.map();map[g.cell(.1,.1)]=100;
 assert(!swept_clear(g,map,p,{0,0,0},.465,.365,.13,&hit));
 assert(hit.at_s==0&&hit.cell==g.cell(.1,.1));
 map=g.map();assert(!swept_clear(g,map,{2.6,0,0},{.2,0,0},.465,.365,.13,&hit));
 assert(std::string(hit.kind)=="BOUNDARY_PRIOR");
 assert(!swept_clear(g,map,{3.4,0,0},{0,0,0},.465,.365,.13,&hit));
 assert(std::string(hit.kind)=="GRID_EXTENT");
 std::cout<<"PASS profiled search sweep vs measured braking, current overlap, boundary/extent diagnostics\n";
 auto next=advance({0,0,1.5707963267948966},{.6,0,0},1.);assert(std::abs(next.x)<1e-6&&std::abs(next.y-.6)<1e-6);
 std::vector<Point> pts;for(int y=-50;y<50;y++)for(int x=1;x<121;x++)pts.push_back({x*.04,y*.04,.01});
 auto t=std::chrono::steady_clock::now();for(int i=0;i<10;i++)g.update(10+i*.067,sensor,pts,p,false);
 auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count()/10;
 std::cout<<"HOST BENCH 12000 rays: "<<ms<<" ms/capture (not Jetson latency)\n";
}
