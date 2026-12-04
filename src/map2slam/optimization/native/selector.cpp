// Method-specific RiSAM selector; the Python process owns this state directly.
#include "selector.h"
#include "sim3_factor.h"

#include <gtsam/geometry/Similarity3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/sam/RISAM.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>

namespace map2slam {
namespace {

using namespace gtsam;
using TLSLoss = noiseModel::mEstimator::TruncatedLeastSquares;

Key key(std::uint64_t id) {
  if (id >= (std::uint64_t{1} << 56)) {
    throw std::invalid_argument("Anchor id exceeds GTSAM Symbol range");
  }
  return Symbol('x', id);
}

Similarity3 decode(const Matrix4& matrix) {
  if (!matrix.allFinite()) {
    throw std::invalid_argument("Nonfinite Sim3 input");
  }

  Matrix3 scaled_rotation = matrix.topLeftCorner<3, 3>();
  double scale = std::cbrt(scaled_rotation.determinant());
  Matrix3 rotation = scaled_rotation / scale;
  if (!(scale > 0) || !rotation.allFinite() ||
      (rotation.transpose() * rotation - Matrix3::Identity()).norm() > 1e-6 ||
      std::abs(matrix(3, 0)) + std::abs(matrix(3, 1)) +
              std::abs(matrix(3, 2)) + std::abs(matrix(3, 3) - 1) >
          1e-9) {
    throw std::invalid_argument("Invalid canonical Sim3");
  }

  // GTSAM's stored translation is canonical translation divided by scale.
  return Similarity3(Rot3(rotation), matrix.topRightCorner<3, 1>() / scale, scale);
}

Matrix4 encode(const Similarity3& value) {
  Matrix4 matrix = value.matrix();
  if (!matrix.allFinite() || !(value.scale() > 0)) {
    throw std::runtime_error("Invalid RiSAM estimate");
  }
  // Preserve raw homogeneous matrices; Python dehomogenizes estimates only.
  return matrix;
}

struct StoredEdge {
  std::string owner;
  std::string kind;
  std::uint64_t first;
  std::uint64_t second;
  std::size_t index;
  std::shared_ptr<Sim3Factor> gaussian;
};

class InspectableLoop : public GenericGraduatedFactor<Sim3Factor> {
 public:
  using GenericGraduatedFactor<Sim3Factor>::GenericGraduatedFactor;
  void set_mu(double mu) {
    *mu_ = mu;
  }
};

}  // namespace

class Selector::Impl {
 public:
  explicit Impl(double cutoff) : cutoff_(cutoff) {
    if (!std::isfinite(cutoff) || cutoff <= 0) {
      throw std::invalid_argument("Invalid RiSAM cutoff");
    }

    loss_ = TLSLoss::Create(std::sqrt(2 * cutoff), TLSLoss::GNC_LINEAR);
    schedule_ = std::make_shared<GraduationScheduler>(
        [this](double mu, double, std::size_t count) {
          max_updates_ = std::max(max_updates_, count + 1);
          if (count >= 99) {
            cap_reached_ = true;
            return 1.;
          }
          if (mu >= 1. - 1e-6) {
            return 1.;
          }
          if (count == 0) {
            return start_mu_;
          }
          return 1.4 * mu / (1. + 0.4 * mu);
        },
        0., 0.);

    RISAMParams params;
    params.incrementOutlierMu = false;
    params.isam2Params.relinearizeThreshold = 0.1;
    params.isam2Params.optimizationParams = ISAM2DoglegLineSearchParams();
    params.isam2Params.findUnusedFactorSlots = false;
    solver_ = std::make_unique<RISAM>(params);
  }

  SelectionResult update(std::uint64_t request_id,
                         const std::vector<NodeInput>& nodes,
                         const std::vector<EdgeInput>& edges,
                         bool reconsider_all) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_ || failed_) {
      throw std::runtime_error("RiSAM session is closed or failed");
    }
    if (request_id <= last_request_id_) {
      throw std::invalid_argument("RiSAM request ids must increase");
    }

    // Validate and decode the entire input before mutating the factor history.
    std::set<std::uint64_t> available(ids_.begin(), ids_.end());
    std::vector<Similarity3> decoded_nodes;
    std::vector<Similarity3> decoded_edges;
    for (const auto& node : nodes) {
      key(node.id);
      if (!available.insert(node.id).second) {
        throw std::invalid_argument("Repeated RiSAM node");
      }

      decoded_nodes.push_back(decode(node.matrix));
    }

    if (available.empty()) {
      throw std::invalid_argument("RiSAM requires an initial node");
    }

    auto owners = owners_;
    for (const auto& edge : edges) {
      if (edge.owner.empty() || !owners.insert(edge.owner).second ||
          !available.count(edge.first) || !available.count(edge.second) ||
          edge.first >= edge.second ||
          (edge.kind != "sequential" && edge.kind != "loop")) {
        throw std::invalid_argument("RiSAM factor identity mismatch");
      }
      if (!edge.sigmas.allFinite() || edge.sigmas.minCoeff() <= 0) {
        throw std::invalid_argument("Invalid RiSAM sigmas");
      }

      if ((edge.sigmas.head<3>().array() - edge.sigmas[0]).abs().maxCoeff() > 1e-12) {
        throw std::invalid_argument("Quaternion selector requires isotropic rotation noise");
      }

      decoded_edges.push_back(decode(edge.matrix));
    }

    try {
      return solve(request_id, nodes, edges, decoded_nodes, decoded_edges,
                   reconsider_all);
    } catch (const std::exception& error) {
      failed_ = true;
      throw std::runtime_error(std::string("RiSAM solve failed: ") + error.what());
    } catch (...) {
      failed_ = true;
      throw std::runtime_error("RiSAM solve failed with an unknown native error");
    }
  }

  void close() {
    std::lock_guard<std::mutex> lock(mutex_);
    closed_ = true;
    solver_.reset();
  }

 private:
  SelectionResult solve(std::uint64_t request_id,
                        const std::vector<NodeInput>& nodes,
                        const std::vector<EdgeInput>& edges,
                        const std::vector<Similarity3>& decoded_nodes,
                        const std::vector<Similarity3>& decoded_edges,
                        bool reconsider_all) {
    const auto begin = std::chrono::steady_clock::now();
    NonlinearFactorGraph fresh;
    Values values;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      auto id = nodes[i].id;
      const auto& initial = decoded_nodes[i];
      original_.insert(key(id), initial);
      values.insert(key(id), initial);
      if (ids_.empty()) {
        auto gauge = std::make_shared<PriorFactor<Similarity3>>(
            key(id), initial, noiseModel::Isotropic::Sigma(7, 1e-6));
        fresh.add(gauge);
        plain_.add(gauge);
      }
      ids_.push_back(id);
    }

    for (std::size_t i = 0; i < edges.size(); ++i) {
      const auto& edge = edges[i];
      const auto& measurement = decoded_edges[i];
      owners_.insert(edge.owner);
      auto gaussian = noiseModel::Diagonal::Sigmas(edge.sigmas);
      auto base = std::make_shared<Sim3Factor>(
          key(edge.first), key(edge.second), measurement, gaussian);
      edges_.push_back({edge.owner, edge.kind, edge.first, edge.second,
                        plain_.size(), base});
      plain_.add(base);
      if (edge.kind == "loop") {
        fresh.add(RISAM::MakeGraduated<Sim3Factor>(loss_, schedule_)(
            key(edge.first), key(edge.second), measurement, gaussian));
      } else {
        fresh.add(std::make_shared<Sim3Factor>(
            key(edge.first), key(edge.second), measurement, gaussian));
        // New nodes inherit the current predecessor correction.
        if (values.exists(key(edge.second))) {
          const Values& source = values.exists(key(edge.first)) ? values : estimate_;
          values.update(key(edge.second),
                        source.at<Similarity3>(key(edge.first)).compose(measurement));
        }
      }
    }

    max_updates_ = 0;
    cap_reached_ = false;
    Values initial = estimate_;
    initial.insert(values);
    double ratio = 0.;
    for (const auto& edge : edges_) {
      if (edge.kind == "loop") {
        ratio = std::max(ratio, edge.gaussian->error(initial) / cutoff_);
      }
    }

    double theta = ratio > 1. ? 1. / (2. * ratio - 1.) : 1.;
    start_mu_ = theta / (1. + theta);

    std::optional<std::set<Key>> reconsider;
    if (reconsider_all) {
      reconsider = std::set<Key>();
      for (const auto& edge : edges_) {
        if (edge.kind == "loop") {
          reconsider->insert(key(edge.first));
          reconsider->insert(key(edge.second));
        }
      }
    }

    auto update = solver_->update(fresh, values, reconsider);
    estimate_ = solver_->calculateEstimate();

    SelectionResult result{};
    result.request_id = request_id;
    result.affected_variables = update.affectedVariables.size();
    for (const auto& edge : edges_) {
      if (update.convexifiedFactors.count(edge.index)) {
        result.convexified.push_back(edge.owner);
      }
    }

    for (const auto item : values) {
      auto id = Symbol(item.key).index();
      result.initializers.push_back({id, encode(values.at<Similarity3>(item.key))});
    }

    for (auto id : ids_) {
      result.nodes.push_back({id, encode(estimate_.at<Similarity3>(key(id)))});
    }

    result.objective = plain_.at(0)->error(estimate_);
    for (const auto& edge : edges_) {
      double cost = edge.gaussian->error(estimate_);
      if (!std::isfinite(cost)) {
        throw std::runtime_error("Nonfinite RiSAM factor cost");
      }
      if (edge.kind == "loop") {
        result.loops.push_back(
            {edge.owner, loss_->weight(std::sqrt(2 * cost)), cost});
        result.objective += loss_->loss(std::sqrt(2 * cost));
      } else {
        result.objective += cost;
      }
      result.costs.push_back(cost);
    }

    result.factors = plain_.size();
    result.start_mu = start_mu_;
    result.max_mu_updates = max_updates_;
    result.mu_budget_reached = cap_reached_;
    result.seconds = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - begin)
                         .count();

    last_request_id_ = request_id;
    return result;
  }

  double cutoff_;
  double start_mu_ = 0.5;
  std::size_t max_updates_ = 0;
  bool cap_reached_ = false;
  bool closed_ = false;
  bool failed_ = false;
  std::uint64_t last_request_id_ = 0;
  std::mutex mutex_;
  std::unique_ptr<RISAM> solver_;
  NonlinearFactorGraph plain_;
  Values original_;
  Values estimate_;
  std::vector<std::uint64_t> ids_;
  std::vector<StoredEdge> edges_;
  std::set<std::string> owners_;
  GraduationScheduler::shared_ptr schedule_;
  noiseModel::mEstimator::Base::shared_ptr loss_;
};

Selector::Selector(double cutoff) : impl_(std::make_unique<Impl>(cutoff)) {}
Selector::~Selector() = default;

SelectionResult Selector::update(std::uint64_t request_id,
                                 const std::vector<NodeInput>& nodes,
                                 const std::vector<EdgeInput>& edges,
                                 bool reconsider_all) {
  return impl_->update(request_id, nodes, edges, reconsider_all);
}

void Selector::close() {
  impl_->close();
}

GradientCheck gradient_check() {
  auto noise = noiseModel::Isotropic::Sigma(7, 0.5);
  auto loss = TLSLoss::Create(1., TLSLoss::GNC_LINEAR);
  auto schedule = std::make_shared<GraduationScheduler>();
  Similarity3 first(Rot3::RzRyRx(.1, -.2, .3), Point3(1., 2., 3.), 1.4);
  Similarity3 second(Rot3::RzRyRx(.2, .1, -.2), Point3(-1., .4, 2.), .8);
  Similarity3 measured = first.between(second).retract(
      (Vector(7) << .15, -.1, .2, .1, .15, -.2, .1).finished());
  InspectableLoop factor(loss, schedule, key(0), key(1), measured, noise);
  Sim3Factor plain(key(0), key(1), measured, noise);

  Values values;
  values.insert(key(0), first);
  values.insert(key(1), second);

  GradientCheck result{};
  for (double mu : {0., 0.05, 0.5, 1.}) {
    factor.set_mu(mu);
    auto [a, b] = factor.linearize(values)->jacobian();
    Vector analytic = -a.transpose() * b;
    auto [base_a, base_b] = plain.linearize(values)->jacobian();
    Vector expected = loss->graduatedWeight(std::sqrt(2 * plain.error(values)), mu) *
                      (-base_a.transpose() * base_b);
    result.max_weighted_base_gradient_error = std::max(
        result.max_weighted_base_gradient_error, (analytic - expected).norm());

    Vector numerical(14);
    for (std::size_t endpoint = 0; endpoint < 2; ++endpoint) {
      for (std::size_t j = 0; j < 7; ++j) {
        Vector delta = Vector::Zero(7);
        delta[j] = 1e-6;
        Values plus = values;
        Values minus = values;
        const auto& state = values.at<Similarity3>(key(endpoint));
        plus.update(key(endpoint), state.retract(delta));
        minus.update(key(endpoint), state.retract(-delta));
        numerical[7 * endpoint + j] =
            (factor.error(plus) - factor.error(minus)) / (2e-6);
      }
    }

    double error = (analytic - numerical).norm() / std::max(1., numerical.norm());
    result.max_relative_gradient_error =
        std::max(result.max_relative_gradient_error, error);
    result.cases.push_back({mu, error, factor.error(values)});
  }

  return result;
}

}  // namespace map2slam
