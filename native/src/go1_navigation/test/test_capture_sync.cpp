#include "go1_navigation/capture_sync.hpp"
#include <cassert>
#include <memory>
#include <iostream>
using go1_capture::AcceptedPoses;
using go1_capture::CaptureQueue;
using Message=std::shared_ptr<int>;
constexpr int64_t second=1000000000LL;
int main(){
  AcceptedPoses<int> poses;CaptureQueue<Message> queue;int pose=0;
  queue.push(10*second,std::make_shared<int>(1),poses);
  poses.add(10*second+1,99);
  assert(!queue.take(10*second+80000000,.5*second,0,poses,pose));
  poses.add(10*second,42);
  assert(*queue.take(10*second+80000000,.5*second,0,poses,pose)==1&&pose==42);
  // Newest is unapproved: process the older exact accepted capture immediately.
  queue.push(11*second,std::make_shared<int>(2),poses);
  queue.push(11*second+33000000,std::make_shared<int>(3),poses);
  poses.add(11*second,43);
  assert(*queue.take(11*second+100000000,.5*second,10*second,poses,pose)==2);
  assert(queue.size()==1&&pose==43);
  assert(!queue.take(12*second,.5*second,11*second,poses,pose));
  assert(queue.size()==0&&queue.unapproved>0);
  // Reproduce continually advancing clouds with poses delayed four frames.
  // The old one-slot handoff never found a match under this arrival ordering.
  AcceptedPoses<int> delayed;CaptureQueue<Message> stream;int64_t used=0;int count=0;
  for(int i=0;i<150;i++){
    const int64_t t=20*second+i*33333333LL;
    stream.push(t,std::make_shared<int>(i),delayed);
    if(i>=4)delayed.add(t-4*33333333LL,i-4);
    auto result=stream.take(t+80000000,.5*second,used,delayed,pose);
    if(result){assert(*result==i-4&&pose==i-4);used=t-4*33333333LL;++count;}
    assert(stream.size()<=8&&delayed.size()<=120);
  }
  assert(count==146);
  // No accepted poses => no result, finite memory; late approval never revives stale depth.
  AcceptedPoses<int> missing;CaptureQueue<Message> outage;
  for(int i=0;i<30;i++)outage.push(30*second+i*33333333LL,std::make_shared<int>(i),missing);
  assert(outage.size()==8&&outage.unapproved==22);
  missing.add(30*second+29*33333333LL,29);
  assert(!outage.take(32*second,.5*second,0,missing,pose));
  assert(outage.size()==0);
  // Future-dated/repeated samples cannot become a new capture.
  outage.push(40*second,std::make_shared<int>(1),missing);missing.add(40*second,1);
  assert(!outage.take(39*second,.5*second,0,missing,pose));
  outage.push(40*second,std::make_shared<int>(1),missing);
  assert(!outage.take(40*second,.5*second,40*second,missing,pose));
  std::cout<<"Exact capture handoff: delayed poses, bounded queues, no stale or rejected reuse PASS\n";
}
