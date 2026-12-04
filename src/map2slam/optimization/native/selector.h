#pragma once

#include <gtsam/base/Matrix.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace map2slam {

struct NodeInput {
  std::uint64_t id;
  gtsam::Matrix4 matrix;
};

struct EdgeInput {
  std::string owner;
  std::string kind;
  std::uint64_t first;
  std::uint64_t second;
  gtsam::Matrix4 matrix;
  gtsam::Vector7 sigmas;
};

struct LoopOutput {
  std::string owner;
  double weight;
  double cost;
};

struct SelectionResult {
  std::uint64_t request_id;
  std::vector<NodeInput> nodes;
  std::vector<NodeInput> initializers;
  std::vector<LoopOutput> loops;
  std::vector<double> costs;
  std::vector<std::string> convexified;
  std::size_t affected_variables;
  std::size_t factors;
  std::size_t max_mu_updates;
  bool mu_budget_reached;
  double objective;
  double start_mu;
  double seconds;
};

struct GradientCase {
  double mu;
  double relative_gradient_error;
  double cost;
};

struct GradientCheck {
  double max_relative_gradient_error;
  double max_weighted_base_gradient_error;
  std::vector<GradientCase> cases;
};

class Selector {
 public:
  explicit Selector(double cutoff);
  ~Selector();
  Selector(const Selector&) = delete;
  Selector& operator=(const Selector&) = delete;

  SelectionResult update(std::uint64_t request_id,
                         const std::vector<NodeInput>& nodes,
                         const std::vector<EdgeInput>& edges,
                         bool reconsider_all);
  void close();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

GradientCheck gradient_check();

}  // namespace map2slam
