#pragma once
#include <Eigen/Eigen>
#include <memory>
#include <map>
#include <array>
#include <vector>
namespace ego_planner {
// Exact nearest sensed point inside 3m; farther distances saturate OUTSIDE all costs.
// This is not a global occupancy oracle or permission to fly through unknown space.
class GridMap {
 std::map<std::array<int,3>,std::vector<Eigen::Vector3d>> tiles;
 static std::array<int,3> key(const Eigen::Vector3d& p) {
  return {{int(std::floor(p.x()/3)),int(std::floor(p.y()/3)),int(std::floor(p.z()/3))}};
 }
 public:
 using Ptr=std::shared_ptr<GridMap>;
 void add(const Eigen::Vector3d& p) {tiles[key(p)].push_back(p);}
 void nearest(const Eigen::Vector3d& p,double& d,Eigen::Vector3d& g) const {
  auto k=key(p); d=3.;g.setZero();
  for(int x=-1;x<=1;++x) for(int y=-1;y<=1;++y) for(int z=-1;z<=1;++z) {
   auto it=tiles.find({{k[0]+x,k[1]+y,k[2]+z}});if(it==tiles.end())continue;
   for(const auto& q:it->second) {Eigen::Vector3d delta=p-q; double v=delta.norm();
    if(v<d){d=v;g=v>1e-12?Eigen::Vector3d(delta/v):Eigen::Vector3d::UnitZ();}}
  }
 }
 void evaluateEDT(const Eigen::Vector3d& p,double& d) const {Eigen::Vector3d g;nearest(p,d,g);}
 void evaluateFirstGrad(const Eigen::Vector3d& p,Eigen::Vector3d& g) const {double d;nearest(p,d,g);}
 int getInflateOccupancy(const Eigen::Vector3d& p) const {double d;evaluateEDT(p,d);return d<1.45;}
};
}
