#pragma once
#include <cstdint>
#include <cstddef>
#include <iterator>
#include <map>
#include <stdexcept>

namespace go1_capture {
// Exact nanosecond keys only: never interpolate through a rejected SDK pose.
template<class T> class AcceptedPoses {
  std::map<int64_t,T> poses_;
 public:
  void add(int64_t stamp,const T& pose) {
    if(stamp<=0)throw std::invalid_argument("INVALID_CAPTURE_STAMP");
    poses_.emplace(stamp,pose);
    while(poses_.size()>120)poses_.erase(poses_.begin());
  }
  const T* get(int64_t stamp)const {
    auto it=poses_.find(stamp);return it==poses_.end()?nullptr:&it->second;
  }
  int64_t latest()const{return poses_.empty()?0:poses_.rbegin()->first;}
  size_t size()const{return poses_.size();}
};

// Own at most eight shared cloud pointers. A new unmatched capture cannot
// evict ALL the older captures that are waiting for their small pose message.
template<class T> class CaptureQueue {
  std::map<int64_t,T> captures_;
 public:
  uint64_t superseded=0,expired=0,unapproved=0;
  template<class P> void push(int64_t stamp,const T& value,const AcceptedPoses<P>& poses) {
    captures_.emplace(stamp,value);
    while(captures_.size()>8) {
      if(!poses.get(captures_.begin()->first))++unapproved;
      captures_.erase(captures_.begin());++superseded;
    }
  }
  template<class P> T take(int64_t now,int64_t max_age,int64_t used,
                           const AcceptedPoses<P>& poses,P& pose) {
    for(auto it=captures_.begin();it!=captures_.end();) {
      const int64_t age=now-it->first;
      if(it->first<=used||age>max_age||age< -20000000LL) {
        if(!poses.get(it->first))++unapproved;
        it=captures_.erase(it);++expired;
      }else ++it;
    }
    for(auto it=captures_.rbegin();it!=captures_.rend();++it) {
      if(const P* accepted=poses.get(it->first)) {
        pose=*accepted;T result=it->second;
        auto end=captures_.upper_bound(it->first);
        superseded+=std::distance(captures_.begin(),end)-1;
        captures_.erase(captures_.begin(),end);
        return result;
      }
    }
    return T{};
  }
  size_t size()const{return captures_.size();}
};
} // namespace go1_capture
