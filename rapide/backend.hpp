#pragma once
#include "rapide/integration/hinge.hpp"
#include "rapide/contact/hard_contact.hpp"
#include "rapide/model/forces.hpp"

namespace rapide {

enum class Backend { ABA, Maximal };

/** Coulomb enforces the NCP; ConvexCone selects the associated cone relaxation.
 */
enum class FrictionModel { Coulomb, ConvexCone };

/** Maximal timestep drift correction; initialization always assembles poses. */
enum class ConstraintStabilization { Projection, Baumgarte };

/** DenseADMM keeps the cold, coupled CPU reference solve. */
enum class MaximalContactSolver { Automatic, DenseADMM };

struct SolverOptions {
  double position_tolerance = 1e-9;
  double orientation_tolerance = 1e-9;
  double velocity_tolerance = 1e-8;
  double rank_threshold = 1e-10;
  double max_translation_correction = .1;
  double max_rotation_correction = .25;
  int max_projection_iterations = 30;
  double contact_margin = 1e-6;
  double contact_tolerance = 1e-11;
  double contact_admm_penalty = 1.;
  // Per ADMM pass. Automatic mode can retry cold and fall back to the full system.
  int max_contact_iterations = 20000;
  double friction_tolerance = 1e-8;
  FrictionModel friction_model = FrictionModel::Coulomb;
  ConstraintStabilization stabilization = ConstraintStabilization::Projection;
  double baumgarte_joint_factor = .01;
  double baumgarte_contact_factor = .01;
  HingeIntegration hinge_integration = HingeIntegration::Standard;

  MaximalContactSolver contact_solver = MaximalContactSolver::Automatic;
  bool contact_warm_start = true;
  bool contact_newton = true;
  // Additional active-set solves before using the bounded coupled system.
  int drive_limit_passes = 4;
  double drive_limit_penalty = .03;

  void validate() const {
    if ((contact_solver != MaximalContactSolver::Automatic &&
         contact_solver != MaximalContactSolver::DenseADMM) ||
        drive_limit_passes < 0 || !std::isfinite(drive_limit_penalty) ||
        drive_limit_penalty <= 0) {
      throw std::invalid_argument("Invalid maximal contact solver options");
    }
    validate_hinge_integration(hinge_integration);
    if (stabilization != ConstraintStabilization::Projection &&
        stabilization != ConstraintStabilization::Baumgarte) {
      throw std::invalid_argument("Invalid constraint stabilization mode");
    }
    for (double factor : {baumgarte_joint_factor, baumgarte_contact_factor}) {
      if (!std::isfinite(factor) || factor < 0 || factor > 1) {
        throw std::invalid_argument("Baumgarte factors must be in [0, 1]");
      }
    }
    for (double x :
         {position_tolerance, orientation_tolerance, velocity_tolerance,
          rank_threshold, max_translation_correction, max_rotation_correction,
          contact_margin, contact_tolerance, contact_admm_penalty,
          friction_tolerance}) {
      if (!std::isfinite(x) || x <= 0) {
        throw std::invalid_argument(
            "Solver tolerances must be positive and finite");
      }
    }
    if (friction_model != FrictionModel::Coulomb &&
        friction_model != FrictionModel::ConvexCone) {
      throw std::invalid_argument("Invalid friction model");
    }
    if (rank_threshold >= 1 || max_projection_iterations < 1 ||
        max_contact_iterations < 1) {
      throw std::invalid_argument("Invalid rank threshold or iteration limit");
    }
  }
};

struct StepReport {
  int constraint_rows = 0;
  int rank = 0;
  int projection_iterations = 0;
  double position_error = 0;
  double orientation_error = 0;
  double velocity_error = 0;
  Eigen::VectorXd constraint_impulses;
  Eigen::VectorXd projection_impulses;
  Eigen::VectorXd impact_impulses;
  double penetration_error = 0;
  double contact_velocity_error = 0;
  /** Baumgarte pre-integration biased velocity residual (zero in projection
   * mode). Final pose/velocity diagnostics above remain physical, uncorrected
   * errors. */
  double stabilization_error = 0;
  /** One per joint drive in the order supplied: the impulse of the servo
   *  and its armature on the joint. Without armature, effort is impulse / dt. */
  Eigen::VectorXd drive_impulses;
  ContactReport contact, contact_impact, contact_projection;
};

/** Backends compile a shared model and expose shared COM body states. */
class SimulationBackend {
public:
  virtual ~SimulationBackend() = default;
  virtual void setup(const Model &model, const SolverOptions &options) = 0;
  virtual const State &state() const = 0;
  virtual const StepReport &report() const = 0;
  virtual void set_state(State state) = 0;

  virtual void set_contact_callback(ContactCallback callback) {
    if (callback) {
      throw std::invalid_argument(
          "This backend does not support hard contacts");
    }
  }

  /** Replace all joint drives. Gains and targets hold until replaced. */
  virtual void set_joint_drives(std::vector<JointDrive> drives) {
    if (!drives.empty()) {
      throw std::invalid_argument("This backend does not support joint drives");
    }
  }

  virtual StepReport advance(double dt, const Forces &forces,
                             const Vec3 &gravity) = 0;
};

} // namespace rapide
