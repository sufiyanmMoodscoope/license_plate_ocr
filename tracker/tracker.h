#pragma once

#include <vector>
#include <deque>
#include <string>

struct TrackState {
    int id;
    float x1, y1, x2, y2;
    float confidence;
    int age;
    int missed;
    bool active;
};

class PlateTracker {
public:
    PlateTracker(float iou_threshold = 0.3f, int max_missed = 15, int min_hits = 3);

    std::vector<TrackState> update(const std::vector<float>& detections, int img_w, int img_h);
    void reset();

private:
    struct KalmanFilter {
        float cx, cy, w, h;
        float vx, vy, vw, vh;
        void predict();
        void update(float mcx, float mcy, float mw, float mh);
    };

    struct Track {
        int id;
        KalmanFilter kf;
        float confidence;
        int age;
        int missed;
        int hits;
        bool active;
        std::deque<float> conf_history;
    };

    int next_id_;
    float iou_threshold_;
    int max_missed_;
    int min_hits_;
    std::vector<Track> tracks_;

    static float iou(float ax1, float ay1, float ax2, float ay2,
                     float bx1, float by1, float bx2, float by2);
    static void greedy_match(const std::vector<std::vector<float>>& cost_matrix,
                             std::vector<int>& detection_to_track,
                             std::vector<int>& track_to_detection);
};