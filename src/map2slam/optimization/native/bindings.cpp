#include "selector.h"
#include "sim3_factor.h"

#include <pybind11/eigen.h>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>

namespace py = pybind11;
using namespace map2slam;

namespace {

template <typename T>
void check_array(const py::array& value, const std::vector<py::ssize_t>& shape,
                 const char* name) {
  if (!value.dtype().equal(py::dtype::of<T>()) ||
      value.ndim() != static_cast<py::ssize_t>(shape.size())) {
    throw std::invalid_argument(std::string(name) + " has invalid dtype or rank");
  }

  for (std::size_t dimension = 0; dimension < shape.size(); ++dimension) {
    if (value.shape(dimension) != shape[dimension]) {
      throw std::invalid_argument(std::string(name) + " has invalid shape");
    }
  }
}

py::array_t<double> matrix_array(const gtsam::Matrix4& matrix) {
  py::array_t<double> array({4, 4});
  auto output = array.mutable_unchecked<2>();
  for (int row = 0; row < 4; ++row) {
    for (int column = 0; column < 4; ++column) {
      output(row, column) = matrix(row, column);
    }
  }

  return array;
}

py::list node_rows(const std::vector<NodeInput>& nodes) {
  py::list rows;
  for (const auto& node : nodes) {
    py::dict row;
    row["id"] = node.id;
    row["matrix"] = matrix_array(node.matrix);
    rows.append(row);
  }

  return rows;
}

py::dict encode_result(const SelectionResult& result) {
  py::list loops;
  for (const auto& loop : result.loops) {
    py::dict row;
    row["owner"] = loop.owner;
    row["weight"] = loop.weight;
    row["cost"] = loop.cost;
    loops.append(row);
  }

  py::dict output;
  output["request_id"] = result.request_id;
  output["mode"] = "selector";
  output["nodes"] = node_rows(result.nodes);
  output["initializers"] = node_rows(result.initializers);
  output["loops"] = loops;
  output["costs"] = result.costs;
  output["convexified"] = result.convexified;
  output["affected_variables"] = result.affected_variables;
  output["factors"] = result.factors;
  output["objective"] = result.objective;
  output["start_mu"] = result.start_mu;
  output["max_mu_updates"] = result.max_mu_updates;
  output["mu_budget_reached"] = result.mu_budget_reached;
  output["seconds"] = result.seconds;
  return output;
}

py::dict update(Selector& selector, std::uint64_t request_id,
                const py::array& node_ids, const py::array& node_matrices,
                const std::vector<std::string>& owners,
                const std::vector<std::string>& kinds,
                const py::array& endpoints, const py::array& edge_matrices,
                const py::array& sigmas, bool reconsider_all) {
  auto node_count = node_ids.ndim() == 1 ? node_ids.shape(0) : 0;
  auto edge_count = static_cast<py::ssize_t>(owners.size());
  check_array<std::uint64_t>(node_ids, {node_count}, "node_ids");
  check_array<double>(node_matrices, {node_count, 4, 4}, "node_matrices");
  check_array<std::uint64_t>(endpoints, {edge_count, 2}, "endpoints");
  check_array<double>(edge_matrices, {edge_count, 4, 4}, "edge_matrices");
  check_array<double>(sigmas, {edge_count, 7}, "sigmas");
  if (kinds.size() != owners.size()) {
    throw std::invalid_argument("Factor kinds and owners have different lengths");
  }

  auto ids =
      py::reinterpret_borrow<py::array_t<std::uint64_t>>(node_ids).unchecked<1>();
  auto poses =
      py::reinterpret_borrow<py::array_t<double>>(node_matrices).unchecked<3>();
  auto pairs =
      py::reinterpret_borrow<py::array_t<std::uint64_t>>(endpoints).unchecked<2>();
  auto measurements =
      py::reinterpret_borrow<py::array_t<double>>(edge_matrices).unchecked<3>();
  auto noise =
      py::reinterpret_borrow<py::array_t<double>>(sigmas).unchecked<2>();

  std::vector<NodeInput> nodes;
  std::vector<EdgeInput> edges;
  nodes.reserve(node_count);
  edges.reserve(edge_count);
  for (py::ssize_t index = 0; index < node_count; ++index) {
    NodeInput node;
    node.id = ids(index);
    for (int row = 0; row < 4; ++row) {
      for (int column = 0; column < 4; ++column) {
        node.matrix(row, column) = poses(index, row, column);
      }
    }
    nodes.push_back(node);
  }

  for (py::ssize_t index = 0; index < edge_count; ++index) {
    EdgeInput edge;
    edge.owner = owners[index];
    edge.kind = kinds[index];
    edge.first = pairs(index, 0);
    edge.second = pairs(index, 1);
    for (int row = 0; row < 4; ++row) {
      for (int column = 0; column < 4; ++column) {
        edge.matrix(row, column) = measurements(index, row, column);
      }
    }

    for (int column = 0; column < 7; ++column) {
      edge.sigmas[column] = noise(index, column);
    }
    edges.push_back(edge);
  }

  // The solver only sees owned C++ copies while Python threads can run.
  SelectionResult result;
  {
    py::gil_scoped_release release;
    result = selector.update(request_id, nodes, edges, reconsider_all);
  }

  return encode_result(result);
}

py::dict check_gradient() {
  GradientCheck result;
  {
    py::gil_scoped_release release;
    result = gradient_check();
  }

  py::list cases;
  for (const auto& value : result.cases) {
    py::dict row;
    row["mu"] = value.mu;
    row["relative_gradient_error"] = value.relative_gradient_error;
    row["cost"] = value.cost;
    cases.append(row);
  }

  py::dict output;
  output["max_relative_gradient_error"] = result.max_relative_gradient_error;
  output["max_weighted_base_gradient_error"] = result.max_weighted_base_gradient_error;
  output["cases"] = cases;
  return output;
}

}  // namespace

PYBIND11_MODULE(_map2slam_risam, module) {
  module.doc() = "Map2SLAM Sim3 GNC-TLS selector built with the installed GTSAM";
  module.attr("build_revision") = MAP2SLAM_GTSAM_REVISION;
  py::class_<Selector>(module, "Selector", py::module_local())
      .def(py::init<double>(), py::arg("cutoff"))
      .def("update", &update, py::arg("request_id"), py::arg("node_ids"),
           py::arg("node_matrices"), py::arg("owners"), py::arg("kinds"),
           py::arg("endpoints"), py::arg("edge_matrices"), py::arg("sigmas"),
           py::arg("reconsider_all") = false)
      .def("close", &Selector::close, py::call_guard<py::gil_scoped_release>());

  module.def("gradient_check", &check_gradient);
  module.attr("sim3_jacobian") = "analytic_quaternion_chordal";
  module.def("sim3_factor_jacobians",
             [](const gtsam::Similarity3& measured,
                const gtsam::Similarity3& first,
                const gtsam::Similarity3& second) {
               Sim3Factor factor(0, 1, measured,
                   gtsam::noiseModel::Isotropic::Sigma(7, 1.));
               gtsam::Matrix h1, h2;
               gtsam::Vector error = factor.evaluateError(first, second, h1, h2);
               return py::make_tuple(error, h1, h2);
             }, py::arg("measured"), py::arg("first"), py::arg("second"));
}
