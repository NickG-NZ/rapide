#include "examples/models/robots.hpp"
#include "rapide/gpu/batch.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
using namespace rapide;
namespace rapide::gpu { extern int experiment; }

int main() {
  std::cout << std::setprecision(12);
  std::cout << "model,worlds,mask,trial,step_us,impulse_diff,state_diff\n";
  for (int worlds : {4096,32768}) {
    for (const std::string name : {"fr3","g1","inline_four","payload"}) {
      auto model = examples::robot_model(name);
      std::vector<State> states;
      std::vector<Forces> loads;
      for (int w=0; w<worlds; ++w) {
        states.push_back(examples::robot_start(model,name,w%8));
        loads.push_back(examples::robot_forces(model,name,w%8));
      }
      gpu::JointSolverOptions config;
      config.solver = gpu::JointSolver::MixedDirect;
      config.baumgarte_factor = .2;
      gpu::BatchSimulator batch(model,worlds,0,config);
      batch.set_states(states);
      batch.set_forces(loads);
      gpu::experiment = 0;
      for (int i=0; i<10; ++i) batch.step(.001);
      const auto reference = batch.states();
      const auto reports = batch.joint_reports();
      std::array<int,12> masks{0,1,2,4,8,24,32,6,3,7,31,0};
      for (int trial=0; trial<3; ++trial) {
        for (int mask : masks) {
          gpu::experiment = (mask & 16) ? 8 : 0;
          batch.step(.001);
          gpu::experiment = mask;
          for (int i=0; i<3; ++i) batch.step(.001);
          const auto start = std::chrono::steady_clock::now();
          for (int i=0; i<50; ++i) batch.step(.001);
          const double us = std::chrono::duration<double,std::micro>(
              std::chrono::steady_clock::now()-start).count()/50;
          auto r = batch.joint_reports();
          double delta=0,err=0;
          for (int w=0; w<worlds; ++w) {
            if(r[w].used_fallback || r[w].rank!=reports[w].rank ||
               !(r[w].stabilization_error<=1e-8)) return 2;
            for (int j=0;j<gpu::max_joint_rows;++j) {
              const double diff=std::abs(r[w].impulses[j]-reports[w].impulses[j]);
              if(!std::isfinite(diff))return 3;
              delta=std::max(delta,diff);
            }
          }
          if (!(mask&8)) {
            auto result=batch.states();
            for (int w=0; w<worlds; ++w) {
              for (size_t j=0;j<model.bodies.size();++j) {
                const auto &a=result[w].bodies[j], &b=reference[w].bodies[j];
                for(double diff:{(a.velocity-b.velocity).norm(),(a.omega-b.omega).norm(),
                       (a.pose.position-b.pose.position).norm(),
                        a.pose.orientation.angularDistance(b.pose.orientation)}) {
                  if(!std::isfinite(diff))return 4;
                  err=std::max(err,diff);
                }
              }
            }
          }
          std::cout << name << ',' << worlds << ',' << mask << ',' << trial << ','
                    << us << ',' << delta << ',';
          if(!(mask&8)) std::cout << err;
          std::cout << std::endl;
          if(err>1e-10||delta>1e-10)return 5;
        }
        std::reverse(masks.begin(),masks.end());
      }
    }
  }
}
