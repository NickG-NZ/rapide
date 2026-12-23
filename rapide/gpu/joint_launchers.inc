// Declared once per hinge layout; see hinge_layout.hpp.
void launch_copy_pair_poses(const double *state, std::size_t count,
                            std::size_t worlds, int a, int b,
                            double *destination, cudaStream_t stream);
void launch_copy_poses(const double *state, std::size_t count,
                       std::size_t worlds, std::size_t bodies,
                       double *destination, cudaStream_t stream);

cudaError_t launch_joint_system(const BodyProperties *bodies,
                                const JointRow *joints, int rows,
                                const double *state, const double *forces,
                                double *predicted, std::size_t count,
                                std::size_t worlds, Vector gravity, double dt,
                                JointSolverOptions options,
                                JointWorkspace workspace, cudaStream_t stream,
                                cudaEvent_t rows_done = nullptr);
cudaError_t launch_dense_joint_matrix(const BodyProperties *bodies,
                                      const JointRow *joints, int rows,
                                      std::size_t worlds, JointWorkspace ws,
                                      cudaStream_t stream);
void launch_joint_solution(const BodyProperties *bodies, const JointRow *joints,
                           int rows, std::size_t active,
                           JointSolverOptions options, JointWorkspace workspace,
                           int *failure, cudaStream_t stream);
void launch_joint_warp(int rows, std::size_t worlds, JointSolverOptions options,
                       JointWorkspace workspace, StepStatus *failure,
                       cudaStream_t stream);
void launch_hinge_projection(const JointRow *joints, HingeTree tree,
                             double *next, std::size_t count,
                             std::size_t worlds, std::size_t active,
                             StepStatus *failure, cudaStream_t stream);

void launch_joint_apply(const BodyProperties *bodies, const JointRow *joints,
                        int rows, double *next, std::size_t count,
                        std::size_t worlds, double dt, JointWorkspace workspace,
                        StepStatus *failure, cudaStream_t stream);

void launch_integrate(const BodyProperties *bodies, const double *state,
                      const double *forces, double *next, std::size_t count,
                      std::size_t worlds, Vector gravity, double dt,
                      int *failure, cudaStream_t stream);
