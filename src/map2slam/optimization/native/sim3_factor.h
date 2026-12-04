#pragma once

#include <gtsam/geometry/Similarity3.h>
#include <gtsam/nonlinear/NoiseModelFactorN.h>
#include <cmath>
#include <stdexcept>

namespace map2slam {

// Selector Sim(3) residual: quaternion distance, Cartesian group-error translation,
// log scale. The zero-error pullback metric matches the original diagonal noise.
class Sim3Factor : public gtsam::NoiseModelFactorN<gtsam::Similarity3, gtsam::Similarity3> {
 public:
  using Base = gtsam::NoiseModelFactorN<gtsam::Similarity3, gtsam::Similarity3>;
  using Base::evaluateError;

  Sim3Factor(gtsam::Key first, gtsam::Key second,
             const gtsam::Similarity3& measurement,
             const gtsam::SharedNoiseModel& noise)
      : Base(expand_noise(noise), first, second), measurement_(measurement) {}

  static gtsam::SharedNoiseModel expand_noise(const gtsam::SharedNoiseModel& noise) {
    const auto diagonal = std::dynamic_pointer_cast<gtsam::noiseModel::Diagonal>(noise);
    if (!diagonal || diagonal->dim() != 7) {
      throw std::invalid_argument("Quaternion selector requires diagonal 7D noise");
    }
    const auto sigmas = diagonal->sigmas();
    if ((sigmas.head<3>().array() - sigmas[0]).abs().maxCoeff() > 1e-12) {
      throw std::invalid_argument("Quaternion selector requires isotropic rotation noise");
    }
    gtsam::Vector expanded(8);
    expanded.head(4).setConstant(sigmas[0]);
    expanded.tail(4) = sigmas.tail(4);
    return gtsam::noiseModel::Diagonal::Sigmas(expanded);
  }

  gtsam::Vector evaluateError(const gtsam::Similarity3& first,
                             const gtsam::Similarity3& second,
                             gtsam::OptionalMatrixType h1,
                             gtsam::OptionalMatrixType h2) const override {
    const auto relative = first.between(second);
    const auto error = measurement_.between(relative);
    const gtsam::Matrix3 rotation = error.rotation().matrix();
    Eigen::Quaterniond quaternion(rotation);
    quaternion.normalize();
    if (quaternion.w() < 0.) {
      quaternion.coeffs() *= -1.;
    }
    const double scalar = quaternion.w();
    const gtsam::Vector3 vector = quaternion.vec();
    gtsam::Vector residual(8);
    residual[0] = 2. * (scalar - 1.);
    residual.segment<3>(1) = 2. * vector;
    residual.segment<3>(4) = error.scale() * error.translation();
    residual[7] = std::log(error.scale());
    if (h1 || h2) {
      gtsam::Matrix local = gtsam::Matrix::Zero(8, 7);
      local.block<1, 3>(0, 0) = -vector.transpose();
      gtsam::Vector7 tangent = gtsam::Vector7::Zero();
      tangent.head<3>() = vector;
      local.block<3, 3>(1, 0) = scalar * gtsam::Matrix3::Identity() +
          gtsam::Similarity3::Hat(tangent).topLeftCorner<3, 3>();
      local.block<3, 3>(4, 3) = error.scale() * rotation;
      local(7, 6) = 1.;
      if (h1) {
        *h1 = -local * relative.inverse().AdjointMap();
      }
      if (h2) {
        *h2 = local;
      }
    }
    return residual;
  }

  gtsam::NonlinearFactor::shared_ptr clone() const override {
    return std::make_shared<Sim3Factor>(*this);
  }

 private:
  gtsam::Similarity3 measurement_;
};

}  // namespace map2slam
