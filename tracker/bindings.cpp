#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include "tracker.h"

namespace py = pybind11;

PYBIND11_MODULE(plate_tracker, m) {
    m.doc() = "C++ license plate tracker with Kalman filter + IoU matching";

    py::class_<TrackState>(m, "TrackState")
        .def_readonly("id", &TrackState::id)
        .def_readonly("x1", &TrackState::x1)
        .def_readonly("y1", &TrackState::y1)
        .def_readonly("x2", &TrackState::x2)
        .def_readonly("y2", &TrackState::y2)
        .def_readonly("confidence", &TrackState::confidence)
        .def_readonly("age", &TrackState::age)
        .def_readonly("missed", &TrackState::missed)
        .def_readonly("active", &TrackState::active)
        .def("__repr__", [](const TrackState& ts) {
            return "<TrackState id=" + std::to_string(ts.id) +
                   " box=(" + std::to_string(int(ts.x1)) + "," + std::to_string(int(ts.y1)) +
                   "," + std::to_string(int(ts.x2)) + "," + std::to_string(int(ts.y2)) +
                   ") conf=" + std::to_string(ts.confidence) +
                   " age=" + std::to_string(ts.age) + ">";
        });

    py::class_<PlateTracker>(m, "PlateTracker")
        .def(py::init<float, int, int>(),
             py::arg("iou_threshold") = 0.3f,
             py::arg("max_missed") = 15,
             py::arg("min_hits") = 3)
        .def("update", [](PlateTracker& self,
                          py::array_t<float> detections,
                          int img_w, int img_h) {
            auto buf = detections.request();
            if (buf.ndim != 2 || buf.shape[1] != 5) {
                throw std::runtime_error("detections must be shape (N, 5): [x1, y1, x2, y2, conf]");
            }
            float* ptr = static_cast<float*>(buf.ptr);
            int n = static_cast<int>(buf.shape[0]);
            std::vector<float> det_vec(ptr, ptr + n * 5);
            return self.update(det_vec, img_w, img_h);
        }, py::arg("detections"), py::arg("img_w"), py::arg("img_h"))
        .def("reset", &PlateTracker::reset);
}