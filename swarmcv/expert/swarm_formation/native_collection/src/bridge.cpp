#include "path_searching/dyn_a_star.h"
#include <cmath>
#include <exception>
extern "C" int swarmformation_native_abi() { return 3; }
extern "C" int swarmformation_astar(const uint8_t* cells, int nx, int ny, double step,
    double sx, double sy, double gx, double gy, double cx, double cy, double* output, int capacity) {
    if (!cells || !output || nx < 5 || ny < 5 || nx > 401 || ny > 401 ||
        capacity < 2 || !std::isfinite(step) || step < .1 || step > 1. ||
        !std::isfinite(sx) || !std::isfinite(sy) || !std::isfinite(gx) || !std::isfinite(gy) || !std::isfinite(cx) || !std::isfinite(cy)) return -1;
    try {
        Eigen::Vector3d start(sx,sy,0), goal(gx,gy,0);
        auto map = std::make_shared<GridMap>(cells,nx,ny,step,Eigen::Vector3d(cx,cy,0));
        AStar search;
        search.initGridMap(map, Eigen::Vector3i(nx,ny,3));
        if (!search.AstarSearch(step,start,goal,false)) return 0;
        auto path=search.getPath();
        if (path.size() > static_cast<size_t>(capacity)) return -2;
        for (size_t i=0; i<path.size(); ++i) { output[2*i]=path[i].x(); output[2*i+1]=path[i].y(); }
        return static_cast<int>(path.size());
    } catch (const std::exception&) { return -3; }
}

extern "C" int swarmformation_astar3d(const uint8_t* cells, int nx, int ny, int nz,
    double step, const double* start_xyz, const double* goal_xyz, const double* center_xyz,
    double* output, int capacity) {
    if (!cells || !output || !start_xyz || !goal_xyz || !center_xyz ||
        nx < 5 || ny < 5 || nz < 5 || nx > 201 || ny > 201 || nz > 65 ||
        static_cast<long long>(nx)*ny*nz > 800000 || capacity < 2 ||
        !std::isfinite(step) || step < .5 || step > 1.) return -1;
    for (int i=0; i<3; ++i) if (!std::isfinite(start_xyz[i]) ||
        !std::isfinite(goal_xyz[i]) || !std::isfinite(center_xyz[i])) return -1;
    try {
        Eigen::Vector3d start(start_xyz[0],start_xyz[1],start_xyz[2]);
        Eigen::Vector3d goal(goal_xyz[0],goal_xyz[1],goal_xyz[2]);
        auto map = std::make_shared<GridMap>(cells,nx,ny,nz,step,
            Eigen::Vector3d(center_xyz[0],center_xyz[1],center_xyz[2]));
        AStar search;
        search.initGridMap(map, Eigen::Vector3i(nx,ny,nz));
        if (!search.AstarSearch(step,start,goal,false)) return 0;
        auto path=search.getPath();
        if (path.size() > static_cast<size_t>(capacity)) return -2;
        for (size_t i=0; i<path.size(); ++i)
            for (int j=0; j<3; ++j) output[3*i+j]=path[i][j];
        return static_cast<int>(path.size());
    } catch (const std::exception&) { return -3; }
}
