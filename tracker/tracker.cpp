#include "tracker.h"
#include <cmath>
#include <algorithm>
#include <limits>

PlateTracker::PlateTracker(float iou_threshold, int max_missed, int min_hits)
    : next_id_(0), iou_threshold_(iou_threshold), max_missed_(max_missed), min_hits_(min_hits) {}

void PlateTracker::reset() {
    tracks_.clear();
    next_id_ = 0;
}

float PlateTracker::iou(float ax1, float ay1, float ax2, float ay2,
                         float bx1, float by1, float bx2, float by2) {
    float inter_x1 = std::max(ax1, bx1);
    float inter_y1 = std::max(ay1, by1);
    float inter_x2 = std::min(ax2, bx2);
    float inter_y2 = std::min(ay2, by2);

    float inter_w = std::max(0.0f, inter_x2 - inter_x1);
    float inter_h = std::max(0.0f, inter_y2 - inter_y1);
    float inter_area = inter_w * inter_h;

    float area_a = (ax2 - ax1) * (ay2 - ay1);
    float area_b = (bx2 - bx1) * (by2 - by1);
    float union_area = area_a + area_b - inter_area;

    return (union_area > 1e-6f) ? inter_area / union_area : 0.0f;
}

void PlateTracker::KalmanFilter::predict() {
    cx += vx;
    cy += vy;
    w  += vw;
    h  += vh;
    vx *= 0.95f;
    vy *= 0.95f;
    vw *= 0.95f;
    vh *= 0.95f;
}

void PlateTracker::KalmanFilter::update(float mcx, float mcy, float mw, float mh) {
    vx = 0.5f * vx + 0.5f * (mcx - cx);
    vy = 0.5f * vy + 0.5f * (mcy - cy);
    vw = 0.5f * vw + 0.5f * (mw - w);
    vh = 0.5f * vh + 0.5f * (mh - h);
    cx = mcx;
    cy = mcy;
    w  = mw;
    h  = mh;
}

void PlateTracker::greedy_match(const std::vector<std::vector<float>>& cost_matrix,
                                std::vector<int>& detection_to_track,
                                std::vector<int>& track_to_detection) {
    int num_detections = static_cast<int>(cost_matrix.size());
    int num_tracks = (num_detections > 0) ? static_cast<int>(cost_matrix[0].size()) : 0;

    detection_to_track.assign(num_detections, -1);
    track_to_detection.assign(num_tracks, -1);

    std::vector<std::pair<float, std::pair<int, int>>> scored;
    for (int d = 0; d < num_detections; ++d) {
        for (int t = 0; t < num_tracks; ++t) {
            if (cost_matrix[d][t] > 0.0f) {
                scored.push_back({cost_matrix[d][t], {d, t}});
            }
        }
    }

    std::sort(scored.begin(), scored.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    for (const auto& s : scored) {
        int d = s.second.first;
        int t = s.second.second;
        if (detection_to_track[d] == -1 && track_to_detection[t] == -1) {
            detection_to_track[d] = t;
            track_to_detection[t] = d;
        }
    }
}

std::vector<TrackState> PlateTracker::update(const std::vector<float>& detections,
                                              int img_w, int img_h) {
    int num_det = static_cast<int>(detections.size()) / 5;

    // --- Predict step for all tracks ---
    for (auto& trk : tracks_) {
        trk.kf.predict();
        trk.missed++;
    }

    if (num_det > 0 && !tracks_.empty()) {
        // Build cost matrix (IoU)
        std::vector<std::vector<float>> cost_matrix(num_det, std::vector<float>(tracks_.size(), 0.0f));
        for (int d = 0; d < num_det; ++d) {
            float dx1 = detections[d * 5];
            float dy1 = detections[d * 5 + 1];
            float dx2 = detections[d * 5 + 2];
            float dy2 = detections[d * 5 + 3];
            for (int t = 0; t < static_cast<int>(tracks_.size()); ++t) {
                float tx1 = tracks_[t].kf.cx - tracks_[t].kf.w / 2.0f;
                float ty1 = tracks_[t].kf.cy - tracks_[t].kf.h / 2.0f;
                float tx2 = tracks_[t].kf.cx + tracks_[t].kf.w / 2.0f;
                float ty2 = tracks_[t].kf.cy + tracks_[t].kf.h / 2.0f;
                float i = iou(dx1, dy1, dx2, dy2, tx1, ty1, tx2, ty2);
                cost_matrix[d][t] = (i >= iou_threshold_) ? i : 0.0f;
            }
        }

        std::vector<int> det_to_trk, trk_to_det;
        greedy_match(cost_matrix, det_to_trk, trk_to_det);

        // Update matched tracks
        for (int d = 0; d < num_det; ++d) {
            if (det_to_trk[d] != -1) {
                int t = det_to_trk[d];
                float cx = (detections[d * 5] + detections[d * 5 + 2]) / 2.0f;
                float cy = (detections[d * 5 + 1] + detections[d * 5 + 3]) / 2.0f;
                float w  = detections[d * 5 + 2] - detections[d * 5];
                float h  = detections[d * 5 + 3] - detections[d * 5 + 1];
                tracks_[t].kf.update(cx, cy, w, h);
                tracks_[t].confidence = detections[d * 5 + 4];
                tracks_[t].age++;
                tracks_[t].missed = 0;
                tracks_[t].hits++;
                tracks_[t].conf_history.push_back(detections[d * 5 + 4]);
                if (tracks_[t].conf_history.size() > 10)
                    tracks_[t].conf_history.pop_front();
            }
        }

        // Create new tracks for unmatched detections
        for (int d = 0; d < num_det; ++d) {
            if (det_to_trk[d] == -1) {
                Track new_trk;
                new_trk.id = next_id_++;
                float cx = (detections[d * 5] + detections[d * 5 + 2]) / 2.0f;
                float cy = (detections[d * 5 + 1] + detections[d * 5 + 3]) / 2.0f;
                float w  = detections[d * 5 + 2] - detections[d * 5];
                float h  = detections[d * 5 + 3] - detections[d * 5 + 1];
                new_trk.kf.cx = cx;
                new_trk.kf.cy = cy;
                new_trk.kf.w  = w;
                new_trk.kf.h  = h;
                new_trk.kf.vx = 0.0f;
                new_trk.kf.vy = 0.0f;
                new_trk.kf.vw = 0.0f;
                new_trk.kf.vh = 0.0f;
                new_trk.confidence = detections[d * 5 + 4];
                new_trk.age = 0;
                new_trk.missed = 0;
                new_trk.hits = 1;
                new_trk.active = false;
                new_trk.conf_history.push_back(detections[d * 5 + 4]);
                tracks_.push_back(new_trk);
            }
        }
    } else if (num_det > 0 && tracks_.empty()) {
        // First detections — create initial tracks
        for (int d = 0; d < num_det; ++d) {
            Track new_trk;
            new_trk.id = next_id_++;
            float cx = (detections[d * 5] + detections[d * 5 + 2]) / 2.0f;
            float cy = (detections[d * 5 + 1] + detections[d * 5 + 3]) / 2.0f;
            float w  = detections[d * 5 + 2] - detections[d * 5];
            float h  = detections[d * 5 + 3] - detections[d * 5 + 1];
            new_trk.kf.cx = cx;
            new_trk.kf.cy = cy;
            new_trk.kf.w  = w;
            new_trk.kf.h  = h;
            new_trk.kf.vx = 0.0f;
            new_trk.kf.vy = 0.0f;
            new_trk.kf.vw = 0.0f;
            new_trk.kf.vh = 0.0f;
            new_trk.confidence = detections[d * 5 + 4];
            new_trk.age = 0;
            new_trk.missed = 0;
            new_trk.hits = 1;
            new_trk.active = false;
            new_trk.conf_history.push_back(detections[d * 5 + 4]);
            tracks_.push_back(new_trk);
        }
    }

    // --- Remove stale tracks ---
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
        [this](const Track& t) { return t.missed > max_missed_; }), tracks_.end());

    // --- Activate tracks that meet min_hits requirement ---
    for (auto& trk : tracks_) {
        if (!trk.active && trk.hits >= min_hits_) {
            trk.active = true;
        }
    }

    // --- Build output ---
    std::vector<TrackState> output;
    for (const auto& trk : tracks_) {
        if (!trk.active) continue;
        TrackState state;
        state.id = trk.id;
        float half_w = trk.kf.w / 2.0f;
        float half_h = trk.kf.h / 2.0f;
        state.x1 = std::max(0.0f, trk.kf.cx - half_w);
        state.y1 = std::max(0.0f, trk.kf.cy - half_h);
        state.x2 = std::min(static_cast<float>(img_w), trk.kf.cx + half_w);
        state.y2 = std::min(static_cast<float>(img_h), trk.kf.cy + half_h);
        state.confidence = trk.confidence;
        state.age = trk.age;
        state.missed = trk.missed;
        state.active = true;
        output.push_back(state);
    }

    return output;
}