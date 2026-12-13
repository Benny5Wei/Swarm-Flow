#pragma once
#include <Eigen/Eigen>
#include <memory>
#include <cstdint>
#include <cmath>
// Injected formation-configuration occupancy, never a fake ROS sensor/map.
class GridMap {
public:
    using Ptr = std::shared_ptr<GridMap>;
    const uint8_t* cells;
    int nx, ny, nz = 0;
    double step;
    Eigen::Vector3d center;
    GridMap(const uint8_t* data, int x, int y, double s, Eigen::Vector3d c)
        : cells(data), nx(x), ny(y), step(s), center(c) {}
    GridMap(const uint8_t* data, int x, int y, int z, double s, Eigen::Vector3d c)
        : cells(data), nx(x), ny(y), nz(z), step(s), center(c) {}
    int getInflateOccupancy(const Eigen::Vector3d& point) const {
        if (!nz && std::abs(point.z()) > step*.1) return 1; // altitude-preserving route
        const int x = static_cast<int>(std::floor((point.x()-center.x())/step+.5))+nx/2;
        const int y = static_cast<int>(std::floor((point.y()-center.y())/step+.5))+ny/2;
        if (x < 1 || y < 1 || x >= nx-1 || y >= ny-1) return 1;
        if (nz) {
            const int z = static_cast<int>(std::floor((point.z()-center.z())/step+.5))+nz/2;
            if (z < 1 || z >= nz-1) return 1;
            return cells[(x*ny+y)*nz+z] != 0;
        }
        return cells[x*ny+y] != 0;
    }
    double getDistance(const Eigen::Vector3d& point) const { return getInflateOccupancy(point) ? 0. : 100.; }
};
