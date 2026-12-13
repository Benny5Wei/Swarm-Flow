// Minimal native OpenCV ArUco detector used by the offline shadow replay.
// It emits JSON only; it has no simulator, control, or calibration interface.
#include <opencv2/aruco.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct Detection {
    int id;
    int x0;
    int y0;
    int x1;
    int y1;
    std::vector<cv::Point2f> corners;
};

void print_json_string(const std::string& value)
{
    std::cout << '"';
    for (const char ch : value) {
        if (ch == '\\' || ch == '"')
            std::cout << '\\';
        std::cout << ch;
    }
    std::cout << '"';
}

int clamp_floor(float value, int upper)
{
    return std::max(0, std::min(upper - 1, static_cast<int>(std::floor(value))));
}

int clamp_ceil(float value, int upper)
{
    return std::max(1, std::min(upper, static_cast<int>(std::ceil(value)) + 1));
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc == 2 && std::string(argv[1]) == "--version") {
        std::cout << CV_VERSION << "\n";
        return 0;
    }
    if (argc != 3 || std::string(argv[1]) != "--input") {
        std::cerr << "usage: aruco_marker_detector --input IMAGE\n";
        return 2;
    }

    const cv::Mat image = cv::imread(argv[2], cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "failed to read image\n";
        return 3;
    }

    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_6X6_1000);
    const auto parameters = cv::aruco::DetectorParameters::create();
    std::vector<std::vector<cv::Point2f>> corners;
    std::vector<int> ids;
    std::vector<std::vector<cv::Point2f>> rejected;
    cv::aruco::detectMarkers(gray, dictionary, corners, ids, parameters, rejected);

    std::vector<Detection> detections;
    for (size_t i = 0; i < ids.size(); ++i) {
        float min_x = static_cast<float>(image.cols);
        float min_y = static_cast<float>(image.rows);
        float max_x = 0.0f;
        float max_y = 0.0f;
        for (const auto& point : corners[i]) {
            min_x = std::min(min_x, point.x);
            min_y = std::min(min_y, point.y);
            max_x = std::max(max_x, point.x);
            max_y = std::max(max_y, point.y);
        }
        const int x0 = clamp_floor(min_x, image.cols);
        const int y0 = clamp_floor(min_y, image.rows);
        const int x1 = std::max(x0 + 1, clamp_ceil(max_x, image.cols));
        const int y1 = std::max(y0 + 1, clamp_ceil(max_y, image.rows));
        detections.push_back({ids[i], x0, y0, x1, y1, corners[i]});
    }
    std::sort(detections.begin(), detections.end(), [](const Detection& a, const Detection& b) {
        if (a.id != b.id)
            return a.id < b.id;
        if (a.y0 != b.y0)
            return a.y0 < b.y0;
        return a.x0 < b.x0;
    });

    std::cout << "{\"schema\":\"aruco-detection-v1\","
              << "\"opencv_version\":";
    print_json_string(CV_VERSION);
    std::cout << ",\"dictionary\":\"DICT_6X6_1000\","
              << "\"image_width\":" << image.cols
              << ",\"image_height\":" << image.rows
              << ",\"detections\":[";
    for (size_t i = 0; i < detections.size(); ++i) {
        if (i != 0)
            std::cout << ',';
        const auto& detection = detections[i];
        std::cout << "{\"id\":" << detection.id
                  << ",\"bbox_xyxy\":[" << detection.x0 << ',' << detection.y0 << ','
                  << detection.x1 << ',' << detection.y1 << "]"
                  << ",\"corners_xy\":[";
        for (size_t j = 0; j < detection.corners.size(); ++j) {
            if (j != 0)
                std::cout << ',';
            std::cout << '[' << detection.corners[j].x << ',' << detection.corners[j].y << ']';
        }
        std::cout << "]}";
    }
    std::cout << "]}\n";
    return 0;
}
