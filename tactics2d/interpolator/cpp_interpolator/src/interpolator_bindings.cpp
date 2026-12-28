#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "bezier.hpp"

namespace py = pybind11;

namespace {

using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

std::vector<std::array<double, 2>> read_curve_controls(const Array& array) {
    if (array.ndim() != 2 || array.shape(1) != 2) {
        throw std::invalid_argument("Control points must have shape (K, 2).");
    }
    auto values = array.unchecked<2>();
    std::vector<std::array<double, 2>> controls(array.shape(0));
    for (py::ssize_t index = 0; index < array.shape(0); ++index) {
        controls[index] = {values(index, 0), values(index, 1)};
    }
    return controls;
}

py::array_t<double> get_curve(const Array& array, int sample_count) {
    auto controls = read_curve_controls(array);
    std::vector<std::array<double, 2>> points;
    {
        py::gil_scoped_release release;
        points = Bezier::get_curve(controls, sample_count);
    }
    const std::vector<py::ssize_t> shape = {static_cast<py::ssize_t>(points.size()),
                                            static_cast<py::ssize_t>(2)};
    py::array_t<double> result(shape);
    auto output = result.mutable_unchecked<2>();
    for (py::ssize_t sample = 0; sample < result.shape(0); ++sample) {
        output(sample, 0) = points[sample][0];
        output(sample, 1) = points[sample][1];
    }
    return result;
}

py::array_t<double> get_curves(const Array& array, int sample_count) {
    if (array.ndim() != 3 || array.shape(2) != 2) {
        throw std::invalid_argument("Control points must have shape (N, K, 2).");
    }
    auto values = array.unchecked<3>();
    std::vector<std::vector<std::array<double, 2>>> controls(
        array.shape(0), std::vector<std::array<double, 2>>(array.shape(1)));
    for (py::ssize_t curve = 0; curve < array.shape(0); ++curve) {
        for (py::ssize_t control = 0; control < array.shape(1); ++control) {
            controls[curve][control] = {values(curve, control, 0),
                                        values(curve, control, 1)};
        }
    }
    std::vector<std::vector<std::array<double, 2>>> points;
    {
        py::gil_scoped_release release;
        points = Bezier::get_curves(controls, sample_count);
    }
    const std::vector<py::ssize_t> shape = {
        array.shape(0),
        static_cast<py::ssize_t>(sample_count),
        static_cast<py::ssize_t>(2),
    };
    py::array_t<double> result(shape);
    auto output = result.mutable_unchecked<3>();
    for (py::ssize_t curve = 0; curve < result.shape(0); ++curve) {
        for (py::ssize_t sample = 0; sample < result.shape(1); ++sample) {
            output(curve, sample, 0) = points[curve][sample][0];
            output(curve, sample, 1) = points[curve][sample][1];
        }
    }
    return result;
}

}  // namespace

PYBIND11_MODULE(cpp_interpolator, m) {
    py::class_<Bezier>(m, "Bezier")
        .def_static("get_curve", &get_curve)
        .def_static("get_curves", &get_curves);
}
